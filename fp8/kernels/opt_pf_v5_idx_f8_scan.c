// SPDX-License-Identifier: Apache-2.0
// Prefill v5.5 Direct-SCAL Gaudi2 TPC-C Kernel:
//   500K Exact Full-Scan FP8->FP8 Indexer — 100% Deterministic Exact-Count ACC32 Pair-Bag Scanner
//   (`opt_pf_v5_idx_f8_scan.o`).
//
// Tensors (4, dim 0 fastest):
//   0 dots_f8    F8  [W, 4, Bq]      MME FP8->FP8 dot products in SRAM bank b (W multiple of 512)
//   1 s_surv_pid I32 [S_cap, Bq]     survivor pair IDs (`blk_id >> 1`)
//   2 s_surv_psc I32 [S_cap, Bq]     packed pair scores `(sc_odd << 16) | sc_even`
//   3 s_meta     I32 [64, Bq]        SRAM per-row state: [0]=slot0 (-1=done), [1]=tau, [2]=n_vis, [3]=n_seg, [4+k]=(st<<16)|en
// SRFs (2):
//   S0 int b0       (starting block index of this tile, multiple of 512)
//   S1 int seg_idx  (segment slot index to write into `s_meta[4 + seg_idx]`)
// Grid: dim 1 = row r in [0 .. Bq) -> add_tpc(..., Bq, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

#define V5FS_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                       \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                      \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                        \
} while (0)

#define V5FS_SQZ_RESET2(P) do { \
    if ((P) == 0) { reset_sqz_cntr(0, 0); reset_sqz_cntr(1, 0); } \
    else if ((P) == 1) { reset_sqz_cntr(2, 0); reset_sqz_cntr(3, 0); } \
    else if ((P) == 2) { reset_sqz_cntr(4, 0); reset_sqz_cntr(5, 0); } \
    else { reset_sqz_cntr(6, 0); reset_sqz_cntr(7, 0); } \
} while (0)

#define V5FS_SQZ_PAIR2(P, DST, TPID, TPSC, VPID, VPSC, BM) do { \
    if ((P) == 0) { v_i32_st_tnsr_sqz((DST), (TPID), 0, (VPID), 0, (BM), 0); v_i32_st_tnsr_sqz((DST), (TPSC), 1, (VPSC), 0, (BM), 0); } \
    else if ((P) == 1) { v_i32_st_tnsr_sqz((DST), (TPID), 2, (VPID), 0, (BM), 0); v_i32_st_tnsr_sqz((DST), (TPSC), 3, (VPSC), 0, (BM), 0); } \
    else if ((P) == 2) { v_i32_st_tnsr_sqz((DST), (TPID), 4, (VPID), 0, (BM), 0); v_i32_st_tnsr_sqz((DST), (TPSC), 5, (VPSC), 0, (BM), 0); } \
    else { v_i32_st_tnsr_sqz((DST), (TPID), 6, (VPID), 0, (BM), 0); v_i32_st_tnsr_sqz((DST), (TPSC), 7, (VPSC), 0, (BM), 0); } \
} while (0)

#define V5FS_SQZ_FLUSH2(P, DST, TPID, TPSC) do { \
    if ((P) == 0) { v_i32_st_tnsr_sqz((DST), (TPID), 0, (int64)0, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((DST), (TPSC), 1, (int64)0, SW_FLUSH, (bool256)0, 0); } \
    else if ((P) == 1) { v_i32_st_tnsr_sqz((DST), (TPID), 2, (int64)0, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((DST), (TPSC), 3, (int64)0, SW_FLUSH, (bool256)0, 0); } \
    else if ((P) == 2) { v_i32_st_tnsr_sqz((DST), (TPID), 4, (int64)0, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((DST), (TPSC), 5, (int64)0, SW_FLUSH, (bool256)0, 0); } \
    else { v_i32_st_tnsr_sqz((DST), (TPID), 6, (int64)0, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((DST), (TPSC), 7, (int64)0, SW_FLUSH, (bool256)0, 0); } \
} while (0)

#define V5FS_SQZ_ONLY4(BF0, BF1, SQZ_P) do {                                                         \
    const short128 wa = v_i16_sel_grt_i16_b(*((const short128*)&(BF0).v1), tau_s, *((const short128*)&(BF0).v1), z16_s); \
    const short128 wb = v_i16_sel_grt_i16_b(*((const short128*)&(BF0).v2), tau_s, *((const short128*)&(BF0).v2), z16_s); \
    const short128 wc = v_i16_sel_grt_i16_b(*((const short128*)&(BF1).v1), tau_s, *((const short128*)&(BF1).v1), z16_s); \
    const short128 wd = v_i16_sel_grt_i16_b(*((const short128*)&(BF1).v2), tau_s, *((const short128*)&(BF1).v2), z16_s); \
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
    surv0 -= (pa + pb);                                                                              \
    surv1 -= (pc + pd);                                                                              \
    V5FS_SQZ_PAIR2((SQZ_P), dst_r, s_surv_pid, s_surv_psc, pid_a, psca, ba);                         \
    V5FS_SQZ_PAIR2((SQZ_P), dst_r, s_surv_pid, s_surv_psc, pid_b, pscb, bb);                         \
    V5FS_SQZ_PAIR2((SQZ_P), dst_r, s_surv_pid, s_surv_psc, pid_c, pscc, bc);                         \
    V5FS_SQZ_PAIR2((SQZ_P), dst_r, s_surv_pid, s_surv_psc, pid_d, pscd, bd);                         \
    pid_a += 256; pid_b += 256; pid_c += 256; pid_d += 256;                                          \
} while (0)

#define V5FS_LOOP512_ACC32(SQZ_P) do {                                                               \
    int5 d0 = (int5){0, 0, r, 0, 0}, d1 = (int5){0, 1, r, 0, 0};                                     \
    int5 d2 = (int5){0, 2, r, 0, 0}, d3 = (int5){0, 3, r, 0, 0};                                     \
    minifloat256 a0 = v_f8_ld_tnsr_b(d0, dots_f8), a1 = v_f8_ld_tnsr_b(d1, dots_f8);                 \
    minifloat256 a2 = v_f8_ld_tnsr_b(d2, dots_f8), a3 = v_f8_ld_tnsr_b(d3, dots_f8);                 \
    d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;                                          \
    minifloat256 b0v = v_f8_ld_tnsr_b(d0, dots_f8), b1v = v_f8_ld_tnsr_b(d1, dots_f8);               \
    minifloat256 b2v = v_f8_ld_tnsr_b(d2, dots_f8), b3v = v_f8_ld_tnsr_b(d3, dots_f8);               \
    d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;                                          \
    float256 ac0 = convert_minifloat256_to_float256(v_f8_max_b(a0, zf8), 0);                         \
    float256 ac1 = convert_minifloat256_to_float256(v_f8_max_b(b0v, zf8), 0);                        \
    ac0 = v_f8_add_b(ac0, v_f8_max_b(a1, zf8));  ac1 = v_f8_add_b(ac1, v_f8_max_b(b1v, zf8));        \
    ac0 = v_f8_add_b(ac0, v_f8_max_b(a2, zf8));  ac1 = v_f8_add_b(ac1, v_f8_max_b(b2v, zf8));        \
    ac0 = v_f8_add_b(ac0, v_f8_max_b(a3, zf8));  ac1 = v_f8_add_b(ac1, v_f8_max_b(b3v, zf8));        \
    bfloat256 pbf0 = convert_float256_to_bfloat256(ac0, 0);                                          \
    bfloat256 pbf1 = convert_float256_to_bfloat256(ac1, 0);                                          \
    if (full_512 >= 2) {                                                                             \
        a0 = v_f8_ld_tnsr_b(d0, dots_f8); a1 = v_f8_ld_tnsr_b(d1, dots_f8);                          \
        a2 = v_f8_ld_tnsr_b(d2, dots_f8); a3 = v_f8_ld_tnsr_b(d3, dots_f8);                          \
        d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;                                      \
        b0v = v_f8_ld_tnsr_b(d0, dots_f8); b1v = v_f8_ld_tnsr_b(d1, dots_f8);                        \
        b2v = v_f8_ld_tnsr_b(d2, dots_f8); b3v = v_f8_ld_tnsr_b(d3, dots_f8);                        \
        d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;                                      \
        const int n_pipe = full_512 - 2;                                                             \
        _Pragma("clang loop unroll(disable)")                                                        \
        for (int t = 0; t < n_pipe; ++t) {                                                           \
            const minifloat256 ma0 = v_f8_max_b(a0, zf8); a0 = v_f8_ld_tnsr_b(d0, dots_f8);          \
            const minifloat256 ma1 = v_f8_max_b(a1, zf8); a1 = v_f8_ld_tnsr_b(d1, dots_f8);          \
            const minifloat256 ma2 = v_f8_max_b(a2, zf8); a2 = v_f8_ld_tnsr_b(d2, dots_f8);          \
            const minifloat256 ma3 = v_f8_max_b(a3, zf8); a3 = v_f8_ld_tnsr_b(d3, dots_f8);          \
            d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;                                  \
            const minifloat256 mb0 = v_f8_max_b(b0v, zf8); b0v = v_f8_ld_tnsr_b(d0, dots_f8);        \
            const minifloat256 mb1 = v_f8_max_b(b1v, zf8); b1v = v_f8_ld_tnsr_b(d1, dots_f8);        \
            const minifloat256 mb2 = v_f8_max_b(b2v, zf8); b2v = v_f8_ld_tnsr_b(d2, dots_f8);        \
            const minifloat256 mb3 = v_f8_max_b(b3v, zf8); b3v = v_f8_ld_tnsr_b(d3, dots_f8);        \
            d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;                                  \
            float256 n0 = convert_minifloat256_to_float256(ma0, 0);                                  \
            float256 n1 = convert_minifloat256_to_float256(mb0, 0);                                  \
            const short128 wa = v_i16_sel_grt_i16_b(*((const short128*)&pbf0.v1), tau_s, *((const short128*)&pbf0.v1), z16_s); \
            const short128 wb = v_i16_sel_grt_i16_b(*((const short128*)&pbf0.v2), tau_s, *((const short128*)&pbf0.v2), z16_s); \
            n0 = v_f8_add_b(n0, ma1);                                                                \
            n1 = v_f8_add_b(n1, mb1);                                                                \
            const short128 wc = v_i16_sel_grt_i16_b(*((const short128*)&pbf1.v1), tau_s, *((const short128*)&pbf1.v1), z16_s); \
            const short128 wd = v_i16_sel_grt_i16_b(*((const short128*)&pbf1.v2), tau_s, *((const short128*)&pbf1.v2), z16_s); \
            n0 = v_f8_add_b(n0, ma2);                                                                \
            n1 = v_f8_add_b(n1, mb2);                                                                \
            const int64 psca = *((const int64*)&wa), pscb = *((const int64*)&wb);                    \
            const int64 pscc = *((const int64*)&wc), pscd = *((const int64*)&wd);                    \
            const int64 pa = v_i32_sel_neq_i32_b(psca, z32, m1_32, z32);                             \
            const int64 pb = v_i32_sel_neq_i32_b(pscb, z32, m1_32, z32);                             \
            n0 = v_f8_add_b(n0, ma3);                                                                \
            n1 = v_f8_add_b(n1, mb3);                                                                \
            const int64 pc = v_i32_sel_neq_i32_b(pscc, z32, m1_32, z32);                             \
            const int64 pd = v_i32_sel_neq_i32_b(pscd, z32, m1_32, z32);                             \
            const bool256 ba = v_i8_cmp_neq_b(*((const char256*)&pa), z8);                           \
            const bool256 bb = v_i8_cmp_neq_b(*((const char256*)&pb), z8);                           \
            const bool256 bc = v_i8_cmp_neq_b(*((const char256*)&pc), z8);                           \
            const bool256 bd = v_i8_cmp_neq_b(*((const char256*)&pd), z8);                           \
            pbf0 = convert_float256_to_bfloat256(n0, 0);                                             \
            pbf1 = convert_float256_to_bfloat256(n1, 0);                                             \
            surv0 -= (pa + pb);                                                                      \
            surv1 -= (pc + pd);                                                                      \
            V5FS_SQZ_PAIR2((SQZ_P), dst_r, s_surv_pid, s_surv_psc, pid_a, psca, ba);                 \
            V5FS_SQZ_PAIR2((SQZ_P), dst_r, s_surv_pid, s_surv_psc, pid_b, pscb, bb);                 \
            V5FS_SQZ_PAIR2((SQZ_P), dst_r, s_surv_pid, s_surv_psc, pid_c, pscc, bc);                 \
            V5FS_SQZ_PAIR2((SQZ_P), dst_r, s_surv_pid, s_surv_psc, pid_d, pscd, bd);                 \
            pid_a += 256; pid_b += 256; pid_c += 256; pid_d += 256;                                  \
        }                                                                                            \
        float256 f0 = convert_minifloat256_to_float256(v_f8_max_b(a0, zf8), 0);                      \
        float256 f1 = convert_minifloat256_to_float256(v_f8_max_b(b0v, zf8), 0);                     \
        f0 = v_f8_add_b(f0, v_f8_max_b(a1, zf8)); f1 = v_f8_add_b(f1, v_f8_max_b(b1v, zf8));         \
        f0 = v_f8_add_b(f0, v_f8_max_b(a2, zf8)); f1 = v_f8_add_b(f1, v_f8_max_b(b2v, zf8));         \
        f0 = v_f8_add_b(f0, v_f8_max_b(a3, zf8)); f1 = v_f8_add_b(f1, v_f8_max_b(b3v, zf8));         \
        V5FS_SQZ_ONLY4(pbf0, pbf1, (SQZ_P));                                                         \
        pbf0 = convert_float256_to_bfloat256(f0, 0);                                                 \
        pbf1 = convert_float256_to_bfloat256(f1, 0);                                                 \
    }                                                                                                \
    V5FS_SQZ_ONLY4(pbf0, pbf1, (SQZ_P));                                                             \
} while (0)

void main(tensor dots_f8, tensor s_surv_pid, tensor s_surv_psc, tensor s_meta, int b0, int seg_idx) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int W     = get_dim_size(dots_f8, 0);
    const int S_cap = get_dim_size(s_surv_pid, 0);

    const int64 lane_i  = (int64)V_LANE_ID_32;
    const uint64 lanes_u = (uint64)lane_i;
    const uint64 l8_u   = lanes_u & 7u;
    const uint64 sh4_u  = ((l8_u ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 sh2_u  = ((l8_u ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 sh1_u  = ((l8_u ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4  = *((const uchar256*)&sh4_u);
    const uchar256 sh2  = *((const uchar256*)&sh2_u);
    const uchar256 sh1  = *((const uchar256*)&sh1_u);
    const ushort128 lane_u16 = read_lane_id_2b_b();

    const minifloat256 zf8 = (minifloat256)0;
    const short128 z16_s = (short128)0;
    const int64    z32   = (int64)0;
    const int64    m1_32 = (int64)-1;
    const char256  z8    = (char256)0;
    const int64    pid_ev0 = (lane_i << 1) + (b0 >> 1);
    const int64    pid_od0 = pid_ev0 + 1;

    int r_cur = start[1];
    int slot0_c = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r_cur, 0, 0, 0}, s_meta));
    int tau_c   = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r_cur, 0, 0, 0}, s_meta));
    int n_vis_c = s_i32_ld_g((__global__ int*)gen_addr((int5){2, r_cur, 0, 0, 0}, s_meta));

    int sqz_id = 0;

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const int slot0 = slot0_c;
        const int tau   = tau_c;
        const int n_vis = n_vis_c;

        const int rn = r + 1;
        if (rn < end[1]) {
            slot0_c = s_i32_ld_g((__global__ int*)gen_addr((int5){0, rn, 0, 0, 0}, s_meta));
            tau_c   = s_i32_ld_g((__global__ int*)gen_addr((int5){1, rn, 0, 0, 0}, s_meta));
            n_vis_c = s_i32_ld_g((__global__ int*)gen_addr((int5){2, rn, 0, 0, 0}, s_meta));
        }

        const int skip = (slot0 < 0) | (slot0 >= S_cap) | (b0 >= n_vis);
        if (skip) {
            if (slot0 >= 0) v_i32_st_tnsr_partial((int5){4 + seg_idx, r, 0, 0, 0}, s_meta, z32, 0, 0);
            continue;
        }

        int n_tile_vis = n_vis - b0;
        if (n_tile_vis > W) n_tile_vis = W;
        const int full_512 = n_tile_vis >> 9;
        int rem_blk = n_tile_vis & 511;
        int c_rem   = full_512 << 9;

        const short128 tau_s = (short128)(short)tau;
        const int p = sqz_id++ & 3;
        const int5 dst_r = (int5){slot0, r, 0, 0, 0};
        V5FS_SQZ_RESET2(p);

        int64 surv0 = z32, surv1 = z32;
        int64 pid_a = pid_ev0;
        int64 pid_b = pid_od0;
        int64 pid_c = pid_ev0 + 128;
        int64 pid_d = pid_od0 + 128;

        if (full_512 > 0) {
            if (p == 0)      { V5FS_LOOP512_ACC32(0); }
            else if (p == 1) { V5FS_LOOP512_ACC32(1); }
            else if (p == 2) { V5FS_LOOP512_ACC32(2); }
            else             { V5FS_LOOP512_ACC32(3); }
        }

        if (rem_blk > 0) {
            int64 pid_lin = lane_i + ((b0 + c_rem) >> 1);
            #pragma clang loop unroll(disable)
            while (rem_blk > 0) {
                const int take = (rem_blk >= 256) ? 256 : rem_blk;
                const bfloat256 h0 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){c_rem, 0, r, 0, 0}, dots_f8), zf8), SW_LINEAR);
                const bfloat256 h1 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){c_rem, 1, r, 0, 0}, dots_f8), zf8), SW_LINEAR);
                const bfloat256 h2 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){c_rem, 2, r, 0, 0}, dots_f8), zf8), SW_LINEAR);
                const bfloat256 h3 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){c_rem, 3, r, 0, 0}, dots_f8), zf8), SW_LINEAR);
                const bfloat128 sa = (h0.v1 + h1.v1) + (h2.v1 + h3.v1);
                const short128 wa_r = v_i16_sel_grt_i16_b(*((const short128*)&sa), tau_s, *((const short128*)&sa), z16_s);
                const short128 wa = (take < 128)
                    ? v_i16_mov_vb(wa_r, 0, z16_s, v_u16_cmp_less_b(lane_u16, (unsigned short)take), 0)
                    : wa_r;
                const int64 psca = *((const int64*)&wa);
                const int64 pa   = v_i32_sel_neq_i32_b(psca, z32, m1_32, z32);
                const bool256 ba = v_i8_cmp_neq_b(*((const char256*)&pa), z8);
                surv0 -= pa;
                V5FS_SQZ_PAIR2(p, dst_r, s_surv_pid, s_surv_psc, pid_lin, psca, ba);
                if (take > 128) {
                    const bfloat128 sb = (h0.v2 + h1.v2) + (h2.v2 + h3.v2);
                    const short128 wb_r = v_i16_sel_grt_i16_b(*((const short128*)&sb), tau_s, *((const short128*)&sb), z16_s);
                    const short128 wb = (take < 256)
                        ? v_i16_mov_vb(wb_r, 0, z16_s, v_u16_cmp_less_b(lane_u16, (unsigned short)(take - 128)), 0)
                        : wb_r;
                    const int64 pscb = *((const int64*)&wb);
                    const int64 pb   = v_i32_sel_neq_i32_b(pscb, z32, m1_32, z32);
                    const bool256 bb = v_i8_cmp_neq_b(*((const char256*)&pb), z8);
                    surv1 -= pb;
                    V5FS_SQZ_PAIR2(p, dst_r, s_surv_pid, s_surv_psc, pid_lin + 64, pscb, bb);
                }
                pid_lin += 128;
                c_rem += 256;
                rem_blk -= take;
            }
        }

        V5FS_SQZ_FLUSH2(p, dst_r, s_surv_pid, s_surv_psc);
        int64 surv_p = surv0 + surv1;
        V5FS_SUM_BCAST1(surv_p, sh4, sh2, sh1);
        const int64 seg_end    = v_i32_min_b((int64)slot0 + surv_p, (int64)S_cap);
        const int64 next_slot0 = v_i32_min_b((seg_end + 63) & ~63, (int64)S_cap);
        const int64 seg_pk     = ((int64)slot0 << 16) | seg_end;
        v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, s_meta, next_slot0, 0, 0);
        v_i32_st_tnsr_partial((int5){4 + seg_idx, r, 0, 0, 0}, s_meta, seg_pk, 0, 0);
    }
}
