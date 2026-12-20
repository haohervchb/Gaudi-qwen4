// SPDX-License-Identifier: Apache-2.0
// Prefill v5.5 Direct-SCAL Gaudi2 TPC-C Kernel:
//   500K Exact Full-Scan FP8->FP8 Indexer — 100% Exact-Count ACC32 + 1-ULP Binary-Search
//   Multi-Tile Hybrid Init+Scan (`opt_pf_v5_idx_f8_mt_init.o`).
//
// Tensors (6, dim 0 fastest):
//   0 dots_f8    F8  [W, 4, Bq]      MME FP8->FP8 dot products in SRAM bank 0 (W multiple of 512)
//   1 positions  I32 [Bq]            logical query positions (< 0 => padding row)
//   2 s_surv_pid I32 [S_cap, Bq]     survivor pair IDs `blk_id >> 1`
//   3 s_surv_psc I32 [S_cap, Bq]     packed pair scores `(sc_odd << 16) | sc_even`
//   4 s_meta     I32 [64, Bq]        SRAM per-row state: [0]=slot0 (-1=done), [1]=tau, [2]=n_vis, [3]=n_seg, [4+k]=(st<<16)|en
//   5 blk_ids    I32 [512, Bq]       output block IDs (written iff n_vis <= 512)
// SRFs (2):
//   S0 int b0    (starting block index of this tile, multiple of 512)
//   S1 int flags (bits[1:0]=seed_w: 0=8192, 1=4096, 2=16384, 3=2048; bit[2]=seed_at_0;
//                 bits[17:8]=k_target [0=>512]; bits[19:18]=drop_bits: 0=>9b, 1=>7b, 2=>6b)
// Grid: dim 1 = row r in [0 .. Bq) -> add_tpc(..., Bq, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

#define V5MT_MAX_VEC 128  // up to 16,384 seed blocks (32 KiB VLM)
#define V5MT_K_BLK   512

__local__ ushort128 v5mt_sc[V5MT_MAX_VEC];

#define V5MT_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                       \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                      \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                        \
} while (0)

#define V5MT_SUM_BCAST3(V0, V1, V2, SH4, SH2, SH1) do {                                              \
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

#define V5MT_BKT3_ACC(U, B1, B2, B3) do {                                                            \
    (B1) = v_i16_add_vb((B1), 1, 0, (B1), v_u16_cmp_geq_b((U), (unsigned short)0x3E00u), 0);         \
    (B2) = v_i16_add_vb((B2), 1, 0, (B2), v_u16_cmp_geq_b((U), (unsigned short)0x4000u), 0);         \
    (B3) = v_i16_add_vb((B3), 1, 0, (B3), v_u16_cmp_geq_b((U), (unsigned short)0x4200u), 0);         \
} while (0)

static inline void v5mt_write_meta(tensor s_meta, int r, int64 lane_i,
                                   int64 slot0_v, int64 tau_v, int n_vis, int n_seg, int64 seg0_pk, int64 seg1_pk) {
    int64 mv = tau_v;
    mv = v_i32_sel_eq_i32_b(lane_i, (int64)0, slot0_v, mv);
    mv = v_i32_sel_eq_i32_b(lane_i, (int64)2, (int64)n_vis, mv);
    mv = v_i32_sel_eq_i32_b(lane_i, (int64)3, (int64)n_seg, mv);
    mv = v_i32_sel_eq_i32_b(lane_i, (int64)4, seg0_pk, mv);
    mv = v_i32_sel_eq_i32_b(lane_i, (int64)5, seg1_pk, mv);
    v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, s_meta, mv, 5, 0);
}

#define V5MT_SQZ_PAIR2_HI(PLO, DST, VPID, VPSC, BM) do { \
    if ((PLO) == 0) { v_i32_st_tnsr_sqz((DST), s_surv_pid, 4, (VPID), 0, (BM), 0); v_i32_st_tnsr_sqz((DST), s_surv_psc, 5, (VPSC), 0, (BM), 0); } \
    else            { v_i32_st_tnsr_sqz((DST), s_surv_pid, 6, (VPID), 0, (BM), 0); v_i32_st_tnsr_sqz((DST), s_surv_psc, 7, (VPSC), 0, (BM), 0); } \
} while (0)

// Exact-count Pass 2 seed emit (4 interleaved vecs/iter, compile-time PLO_C, 100% exact pair_acc!)
#define V5MT_EMIT_SEED4(PLO_C) do {                                                                  \
    if ((PLO_C) == 0) { reset_sqz_cntr(0, 0); reset_sqz_cntr(1, 0); }                                \
    else              { reset_sqz_cntr(2, 0); reset_sqz_cntr(3, 0); }                                \
    int64 sp_a = (lane_i << 1) + ((b0 + seed_base) >> 1);                                            \
    int64 sp_b = sp_a + 1, sp_c = sp_a + 128, sp_d = sp_b + 128;                                     \
    _Pragma("clang loop unroll(disable)")                                                            \
    for (int ti = 0; ti < n_tiles; ti += 4) {                                                        \
        const ushort128 u0 = v5mt_sc[ti + 0], u1 = v5mt_sc[ti + 1];                                  \
        const ushort128 u2 = v5mt_sc[ti + 2], u3 = v5mt_sc[ti + 3];                                  \
        const ushort128 w0 = v_u16_sel_geq_u16_b(u0, th16, v_u16_max_b(u0, one16), z16);             \
        const ushort128 w1 = v_u16_sel_geq_u16_b(u1, th16, v_u16_max_b(u1, one16), z16);             \
        const ushort128 w2 = v_u16_sel_geq_u16_b(u2, th16, v_u16_max_b(u2, one16), z16);             \
        const ushort128 w3 = v_u16_sel_geq_u16_b(u3, th16, v_u16_max_b(u3, one16), z16);             \
        const int64 p0 = *((const int64*)&w0), p1 = *((const int64*)&w1);                            \
        const int64 p2 = *((const int64*)&w2), p3 = *((const int64*)&w3);                            \
        const int64 m0 = v_i32_sel_neq_i32_b(p0, z32, m1_32, z32);                                   \
        const int64 m1 = v_i32_sel_neq_i32_b(p1, z32, m1_32, z32);                                   \
        const int64 m2 = v_i32_sel_neq_i32_b(p2, z32, m1_32, z32);                                   \
        const int64 m3 = v_i32_sel_neq_i32_b(p3, z32, m1_32, z32);                                   \
        const bool256 b0m = v_i8_cmp_neq_b(*((const char256*)&m0), z8);                              \
        const bool256 b1m = v_i8_cmp_neq_b(*((const char256*)&m1), z8);                              \
        const bool256 b2m = v_i8_cmp_neq_b(*((const char256*)&m2), z8);                              \
        const bool256 b3m = v_i8_cmp_neq_b(*((const char256*)&m3), z8);                              \
        pair_acc0 -= (m0 + m1);                                                                      \
        pair_acc1 -= (m2 + m3);                                                                      \
        v_i32_st_tnsr_sqz(dst0, s_surv_pid, (PLO_C) ? 2 : 0, sp_a, 0, b0m, 0);                       \
        v_i32_st_tnsr_sqz(dst0, s_surv_psc, (PLO_C) ? 3 : 1, p0,   0, b0m, 0);                       \
        v_i32_st_tnsr_sqz(dst0, s_surv_pid, (PLO_C) ? 2 : 0, sp_b, 0, b1m, 0);                       \
        v_i32_st_tnsr_sqz(dst0, s_surv_psc, (PLO_C) ? 3 : 1, p1,   0, b1m, 0);                       \
        v_i32_st_tnsr_sqz(dst0, s_surv_pid, (PLO_C) ? 2 : 0, sp_c, 0, b2m, 0);                       \
        v_i32_st_tnsr_sqz(dst0, s_surv_psc, (PLO_C) ? 3 : 1, p2,   0, b2m, 0);                       \
        v_i32_st_tnsr_sqz(dst0, s_surv_pid, (PLO_C) ? 2 : 0, sp_d, 0, b3m, 0);                       \
        v_i32_st_tnsr_sqz(dst0, s_surv_psc, (PLO_C) ? 3 : 1, p3,   0, b3m, 0);                       \
        sp_a += 256; sp_b += 256; sp_c += 256; sp_d += 256;                                          \
    }                                                                                                \
    v_i32_st_tnsr_sqz(dst0, s_surv_pid, (PLO_C) ? 2 : 0, z32, SW_FLUSH, (bool256)0, 0);              \
    v_i32_st_tnsr_sqz(dst0, s_surv_psc, (PLO_C) ? 3 : 1, z32, SW_FLUSH, (bool256)0, 0);              \
} while (0)

#define V5MT_TAIL_SQZ4(BF0, BF1, PLO_C) do {                                                         \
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
    tail_acc0 -= (pa + pb);                                                                          \
    tail_acc1 -= (pc + pd);                                                                          \
    v_i32_st_tnsr_sqz(dst_tail, s_surv_pid, (PLO_C) ? 6 : 4, pid_a, 0, ba, 0);                       \
    v_i32_st_tnsr_sqz(dst_tail, s_surv_psc, (PLO_C) ? 7 : 5, psca,  0, ba, 0);                       \
    v_i32_st_tnsr_sqz(dst_tail, s_surv_pid, (PLO_C) ? 6 : 4, pid_b, 0, bb, 0);                       \
    v_i32_st_tnsr_sqz(dst_tail, s_surv_psc, (PLO_C) ? 7 : 5, pscb,  0, bb, 0);                       \
    v_i32_st_tnsr_sqz(dst_tail, s_surv_pid, (PLO_C) ? 6 : 4, pid_c, 0, bc, 0);                       \
    v_i32_st_tnsr_sqz(dst_tail, s_surv_psc, (PLO_C) ? 7 : 5, pscc,  0, bc, 0);                       \
    v_i32_st_tnsr_sqz(dst_tail, s_surv_pid, (PLO_C) ? 6 : 4, pid_d, 0, bd, 0);                       \
    v_i32_st_tnsr_sqz(dst_tail, s_surv_psc, (PLO_C) ? 7 : 5, pscd,  0, bd, 0);                       \
    pid_a += 256; pid_b += 256; pid_c += 256; pid_d += 256;                                          \
} while (0)

#define V5MT_TAIL_PIPE(PLO_C) do {                                                                   \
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
    if (pre_512 >= 2) {                                                                              \
        a0 = v_f8_ld_tnsr_b(d0, dots_f8); a1 = v_f8_ld_tnsr_b(d1, dots_f8);                          \
        a2 = v_f8_ld_tnsr_b(d2, dots_f8); a3 = v_f8_ld_tnsr_b(d3, dots_f8);                          \
        d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;                                      \
        b0v = v_f8_ld_tnsr_b(d0, dots_f8); b1v = v_f8_ld_tnsr_b(d1, dots_f8);                        \
        b2v = v_f8_ld_tnsr_b(d2, dots_f8); b3v = v_f8_ld_tnsr_b(d3, dots_f8);                        \
        d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;                                      \
        const int n_pipe = pre_512 - 2;                                                              \
        _Pragma("clang loop unroll(disable)")                                                        \
        for (int k = 0; k < n_pipe; ++k) {                                                           \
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
            n0 = v_f8_add_b(n0, ma1); n1 = v_f8_add_b(n1, mb1);                                      \
            const short128 wc = v_i16_sel_grt_i16_b(*((const short128*)&pbf1.v1), tau_s, *((const short128*)&pbf1.v1), z16_s); \
            const short128 wd = v_i16_sel_grt_i16_b(*((const short128*)&pbf1.v2), tau_s, *((const short128*)&pbf1.v2), z16_s); \
            n0 = v_f8_add_b(n0, ma2); n1 = v_f8_add_b(n1, mb2);                                      \
            const int64 psca = *((const int64*)&wa), pscb = *((const int64*)&wb);                    \
            const int64 pscc = *((const int64*)&wc), pscd = *((const int64*)&wd);                    \
            const int64 pa = v_i32_sel_neq_i32_b(psca, z32, m1_32, z32);                             \
            const int64 pb = v_i32_sel_neq_i32_b(pscb, z32, m1_32, z32);                             \
            n0 = v_f8_add_b(n0, ma3); n1 = v_f8_add_b(n1, mb3);                                      \
            const int64 pc = v_i32_sel_neq_i32_b(pscc, z32, m1_32, z32);                             \
            const int64 pd = v_i32_sel_neq_i32_b(pscd, z32, m1_32, z32);                             \
            const bool256 ba = v_i8_cmp_neq_b(*((const char256*)&pa), z8);                           \
            const bool256 bb = v_i8_cmp_neq_b(*((const char256*)&pb), z8);                           \
            const bool256 bc = v_i8_cmp_neq_b(*((const char256*)&pc), z8);                           \
            const bool256 bd = v_i8_cmp_neq_b(*((const char256*)&pd), z8);                           \
            pbf0 = convert_float256_to_bfloat256(n0, 0);                                             \
            pbf1 = convert_float256_to_bfloat256(n1, 0);                                             \
            tail_acc0 -= (pa + pb);                                                                  \
            tail_acc1 -= (pc + pd);                                                                  \
            v_i32_st_tnsr_sqz(dst_tail, s_surv_pid, (PLO_C) ? 6 : 4, pid_a, 0, ba, 0);               \
            v_i32_st_tnsr_sqz(dst_tail, s_surv_psc, (PLO_C) ? 7 : 5, psca,  0, ba, 0);               \
            v_i32_st_tnsr_sqz(dst_tail, s_surv_pid, (PLO_C) ? 6 : 4, pid_b, 0, bb, 0);               \
            v_i32_st_tnsr_sqz(dst_tail, s_surv_psc, (PLO_C) ? 7 : 5, pscb,  0, bb, 0);               \
            v_i32_st_tnsr_sqz(dst_tail, s_surv_pid, (PLO_C) ? 6 : 4, pid_c, 0, bc, 0);               \
            v_i32_st_tnsr_sqz(dst_tail, s_surv_psc, (PLO_C) ? 7 : 5, pscc,  0, bc, 0);               \
            v_i32_st_tnsr_sqz(dst_tail, s_surv_pid, (PLO_C) ? 6 : 4, pid_d, 0, bd, 0);               \
            v_i32_st_tnsr_sqz(dst_tail, s_surv_psc, (PLO_C) ? 7 : 5, pscd,  0, bd, 0);               \
            pid_a += 256; pid_b += 256; pid_c += 256; pid_d += 256;                                  \
        }                                                                                            \
        float256 f0 = convert_minifloat256_to_float256(v_f8_max_b(a0, zf8), 0);                      \
        float256 f1 = convert_minifloat256_to_float256(v_f8_max_b(b0v, zf8), 0);                     \
        f0 = v_f8_add_b(f0, v_f8_max_b(a1, zf8)); f1 = v_f8_add_b(f1, v_f8_max_b(b1v, zf8));         \
        f0 = v_f8_add_b(f0, v_f8_max_b(a2, zf8)); f1 = v_f8_add_b(f1, v_f8_max_b(b2v, zf8));         \
        f0 = v_f8_add_b(f0, v_f8_max_b(a3, zf8)); f1 = v_f8_add_b(f1, v_f8_max_b(b3v, zf8));         \
        V5MT_TAIL_SQZ4(pbf0, pbf1, (PLO_C));                                                         \
        pbf0 = convert_float256_to_bfloat256(f0, 0);                                                 \
        pbf1 = convert_float256_to_bfloat256(f1, 0);                                                 \
    }                                                                                                \
    V5MT_TAIL_SQZ4(pbf0, pbf1, (PLO_C));                                                             \
} while (0)

void main(tensor dots_f8, tensor positions, tensor s_surv_pid, tensor s_surv_psc, tensor s_meta, tensor blk_ids,
          int b0, int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int W     = get_dim_size(dots_f8, 0);
    const int S_cap = get_dim_size(s_surv_pid, 0);
    const int64 S_cap_v = (int64)S_cap;

    int seed_w = 8192;
    const int smode = flags & 3;
    if (smode == 1)      seed_w = 4096;
    else if (smode == 2) seed_w = 16384;
    else if (smode == 3) seed_w = 2048;
    if (seed_w > W) seed_w = W;
    const int seed_at_0 = (flags >> 2) & 1;
    const int k_tgt_raw = (flags >> 8) & 0x3FF;
    const int k_target  = (k_tgt_raw > 0) ? k_tgt_raw : V5MT_K_BLK;
    const int drop_sel  = (flags >> 18) & 3;
    const int bit_stop  = (drop_sel == 2) ? 3 : ((drop_sel == 1) ? 2 : 0);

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

    const ushort128 z16   = (ushort128)0u;
    const ushort128 one16 = (ushort128)1u;
    const short128  z16_s = (short128)0;
    const int64     z32   = (int64)0;
    const int64     m1_32 = (int64)-1;
    const char256   z8    = (char256)0;
    const minifloat256 zf8 = (minifloat256)0;
    const int64 target_v  = (int64)k_target;

    int sqz_id = 0;
    int pos_c = s_i32_ld_g((__global__ int*)gen_addr((int5){start[1], 0, 0, 0, 0}, positions));

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = pos_c;
        if (r + 1 < end[1]) {
            pos_c = s_i32_ld_g((__global__ int*)gen_addr((int5){r + 1, 0, 0, 0, 0}, positions));
        }
        if (pos < 0) {
            v5mt_write_meta(s_meta, r, lane_i, m1_32, z32, 0, 0, z32, z32);
            continue;
        }
        const int n_vis = (pos + 1) >> 2;
        if (n_vis <= V5MT_K_BLK) {
            #pragma clang loop unroll(disable)
            for (int k = 0; k < 512; k += 64) {
                const int64 idx = lane_i + k;
                v_i32_st_tnsr((int5){k, r, 0, 0, 0}, blk_ids, v_i32_sel_less_i32_b(idx, n_vis, idx, m1_32));
            }
            v5mt_write_meta(s_meta, r, lane_i, m1_32, z32, n_vis, 0, z32, z32);
            continue;
        }

        int n_tile_vis = n_vis - b0;
        if (n_tile_vis <= 0) {
            v5mt_write_meta(s_meta, r, lane_i, z32, z32, n_vis, 0, z32, z32);
            continue;
        }
        if (n_tile_vis > W) n_tile_vis = W;

        const int seed_base = (seed_at_0 || n_tile_vis <= seed_w) ? 0 : ((n_tile_vis - seed_w) & ~511);
        const int n_seed    = (n_tile_vis >= seed_base + seed_w) ? seed_w : (n_tile_vis & ~511);
        const int seed_512  = n_seed >> 9;
        const int n_tiles   = seed_512 << 2;

        // Pass 0: Peeled 0-Branch Pure ACC32 2-Stage SW-Pipelined 4H ReLU-Sum -> `v5mt_sc` + 3 Brackets!
        short128 b1 = 0, b2 = 0, b3 = 0;
        {
            int5 d0 = (int5){seed_base, 0, r, 0, 0}, d1 = (int5){seed_base, 1, r, 0, 0};
            int5 d2 = (int5){seed_base, 2, r, 0, 0}, d3 = (int5){seed_base, 3, r, 0, 0};
            minifloat256 a0 = v_f8_ld_tnsr_b(d0, dots_f8), a1 = v_f8_ld_tnsr_b(d1, dots_f8);
            minifloat256 a2 = v_f8_ld_tnsr_b(d2, dots_f8), a3 = v_f8_ld_tnsr_b(d3, dots_f8);
            d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;
            minifloat256 b0v = v_f8_ld_tnsr_b(d0, dots_f8), b1v = v_f8_ld_tnsr_b(d1, dots_f8);
            minifloat256 b2v = v_f8_ld_tnsr_b(d2, dots_f8), b3v = v_f8_ld_tnsr_b(d3, dots_f8);
            d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;
            int out_t = 0;
            const int n_p0 = seed_512 - 1;
            #pragma clang loop unroll(disable)
            for (int k = 0; k < n_p0; ++k) {
                const minifloat256 ma0 = v_f8_max_b(a0, zf8); a0 = v_f8_ld_tnsr_b(d0, dots_f8);
                const minifloat256 ma1 = v_f8_max_b(a1, zf8); a1 = v_f8_ld_tnsr_b(d1, dots_f8);
                const minifloat256 ma2 = v_f8_max_b(a2, zf8); a2 = v_f8_ld_tnsr_b(d2, dots_f8);
                const minifloat256 ma3 = v_f8_max_b(a3, zf8); a3 = v_f8_ld_tnsr_b(d3, dots_f8);
                d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;
                const minifloat256 mb0 = v_f8_max_b(b0v, zf8); b0v = v_f8_ld_tnsr_b(d0, dots_f8);
                const minifloat256 mb1 = v_f8_max_b(b1v, zf8); b1v = v_f8_ld_tnsr_b(d1, dots_f8);
                const minifloat256 mb2 = v_f8_max_b(b2v, zf8); b2v = v_f8_ld_tnsr_b(d2, dots_f8);
                const minifloat256 mb3 = v_f8_max_b(b3v, zf8); b3v = v_f8_ld_tnsr_b(d3, dots_f8);
                d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;
                float256 ac0 = convert_minifloat256_to_float256(ma0, 0);
                float256 ac1 = convert_minifloat256_to_float256(mb0, 0);
                ac0 = v_f8_add_b(ac0, ma1); ac1 = v_f8_add_b(ac1, mb1);
                ac0 = v_f8_add_b(ac0, ma2); ac1 = v_f8_add_b(ac1, mb2);
                ac0 = v_f8_add_b(ac0, ma3); ac1 = v_f8_add_b(ac1, mb3);
                const bfloat256 bf0 = convert_float256_to_bfloat256(ac0, 0);
                const bfloat256 bf1 = convert_float256_to_bfloat256(ac1, 0);
                const ushort128 u0 = *((const ushort128*)&bf0.v1);
                const ushort128 u1 = *((const ushort128*)&bf0.v2);
                const ushort128 u2 = *((const ushort128*)&bf1.v1);
                const ushort128 u3 = *((const ushort128*)&bf1.v2);
                v5mt_sc[out_t + 0] = u0; v5mt_sc[out_t + 1] = u1;
                v5mt_sc[out_t + 2] = u2; v5mt_sc[out_t + 3] = u3;
                out_t += 4;
                V5MT_BKT3_ACC(u0, b1, b2, b3);
                V5MT_BKT3_ACC(u1, b1, b2, b3);
                V5MT_BKT3_ACC(u2, b1, b2, b3);
                V5MT_BKT3_ACC(u3, b1, b2, b3);
            }
            {
                float256 ac0 = convert_minifloat256_to_float256(v_f8_max_b(a0, zf8), 0);
                float256 ac1 = convert_minifloat256_to_float256(v_f8_max_b(b0v, zf8), 0);
                ac0 = v_f8_add_b(ac0, v_f8_max_b(a1, zf8)); ac1 = v_f8_add_b(ac1, v_f8_max_b(b1v, zf8));
                ac0 = v_f8_add_b(ac0, v_f8_max_b(a2, zf8)); ac1 = v_f8_add_b(ac1, v_f8_max_b(b2v, zf8));
                ac0 = v_f8_add_b(ac0, v_f8_max_b(a3, zf8)); ac1 = v_f8_add_b(ac1, v_f8_max_b(b3v, zf8));
                const bfloat256 bf0 = convert_float256_to_bfloat256(ac0, 0);
                const bfloat256 bf1 = convert_float256_to_bfloat256(ac1, 0);
                const ushort128 u0 = *((const ushort128*)&bf0.v1);
                const ushort128 u1 = *((const ushort128*)&bf0.v2);
                const ushort128 u2 = *((const ushort128*)&bf1.v1);
                const ushort128 u3 = *((const ushort128*)&bf1.v2);
                v5mt_sc[out_t + 0] = u0; v5mt_sc[out_t + 1] = u1;
                v5mt_sc[out_t + 2] = u2; v5mt_sc[out_t + 3] = u3;
                V5MT_BKT3_ACC(u0, b1, b2, b3);
                V5MT_BKT3_ACC(u1, b1, b2, b3);
                V5MT_BKT3_ACC(u2, b1, b2, b3);
                V5MT_BKT3_ACC(u3, b1, b2, b3);
            }
        }

        const int128 w1 = convert_short128_to_int128(b1, 0);
        const int128 w2 = convert_short128_to_int128(b2, 0);
        const int128 w3 = convert_short128_to_int128(b3, 0);
        int64 s1 = w1.v1 + w1.v2, s2 = w2.v1 + w2.v2, s3 = w3.v1 + w3.v2;
        V5MT_SUM_BCAST3(s1, s2, s3, sh4, sh2, sh1);

        uint64 th_u = (uint64)0x3E00u;
        {
            const bool64 g2 = v_i32_cmp_geq_b(s2, target_v);
            th_u = v_u32_mov_vb((uint64)0x4000u, 0, th_u, g2, 0);
            const bool64 g3 = v_i32_cmp_geq_b(s3, target_v);
            th_u = v_u32_mov_vb((uint64)0x4200u, 0, th_u, g3, 0);
        }

        // Pass 1: 4-Way SW-Pipelined Binary Search (`bit = 8..bit_stop`, 2.25 cyc/vec!)
        #pragma clang loop unroll(disable)
        for (int bit = 8; bit >= bit_stop; --bit) {
            const uint64 mid_32 = th_u | ((uint64)1u << bit);
            const uint64 mid_d  = mid_32 | (mid_32 << 16);
            const ushort128 mid16 = *((const ushort128*)&mid_d);

            short128 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            ushort128 k0 = v5mt_sc[0], k1 = v5mt_sc[1], k2 = v5mt_sc[2], k3 = v5mt_sc[3];
            #pragma clang loop unroll(disable)
            for (int v = 4; v < n_tiles; v += 4) {
                const ushort128 n0 = v5mt_sc[v + 0], n1 = v5mt_sc[v + 1];
                const ushort128 n2 = v5mt_sc[v + 2], n3 = v5mt_sc[v + 3];
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(k0, mid16), 0);
                c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(k1, mid16), 0);
                c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(k2, mid16), 0);
                c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(k3, mid16), 0);
                k0 = n0; k1 = n1; k2 = n2; k3 = n3;
            }
            c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(k0, mid16), 0);
            c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(k1, mid16), 0);
            c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(k2, mid16), 0);
            c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(k3, mid16), 0);
            const int128 rw = convert_short128_to_int128((c0 + c1) + (c2 + c3), 0);
            int64 cnt = rw.v1 + rw.v2;
            V5MT_SUM_BCAST1(cnt, sh4, sh2, sh1);
            th_u = v_u32_mov_vb(mid_32, 0, th_u, v_i32_cmp_geq_b(cnt, target_v), 0);
        }

        th_u = v_u32_mov_vb((uint64)0u, 0, th_u, v_i32_cmp_less_b(s1, target_v), 0);
        const uint64 th_d = th_u | (th_u << 16);
        const ushort128 th16 = *((const ushort128*)&th_d);

        // Pass 2: Exact-Count Seed Emit -> seg 0 at `[0 .. seg0_end)` (ZERO pipeline races!)
        const int plo = (sqz_id++) & 1;
        const int5 dst0 = (int5){0, r, 0, 0, 0};
        int64 pair_acc0 = z32, pair_acc1 = z32;
        if (plo == 0) { V5MT_EMIT_SEED4(0); }
        else          { V5MT_EMIT_SEED4(1); }
        int64 pair_acc = pair_acc0 + pair_acc1;
        V5MT_SUM_BCAST1(pair_acc, sh4, sh2, sh1);
        const int64 seg0_end = v_i32_min_b(pair_acc, S_cap_v);

        const int post_start = seed_base + n_seed;
        const int post_rem   = n_tile_vis - post_start;
        if (seed_base == 0 && post_rem <= 0) {
            const int64 slot_next = v_i32_min_b((seg0_end + 63) & ~63, S_cap_v);
            v5mt_write_meta(s_meta, r, lane_i, slot_next, as_int64(th_u), n_vis, 2, seg0_end, z32);
            continue;
        }

        // Pass 3: Exact-Count ACC32 Tail Scanner -> seg 1 at `[dst_tail_x .. seg1_end)`!
        const int dst_tail_x = n_seed >> 1;
        const int5 dst_tail = (int5){dst_tail_x, r, 0, 0, 0};
        if (plo == 0) { reset_sqz_cntr(4, 0); reset_sqz_cntr(5, 0); }
        else          { reset_sqz_cntr(6, 0); reset_sqz_cntr(7, 0); }
        const short128 tau_s = *((const short128*)&th16);
        int64 tail_acc0 = z32, tail_acc1 = z32;

        const int pre_512 = seed_base >> 9;
        int64 pid_a = (lane_i << 1) + (b0 >> 1);
        int64 pid_b = pid_a + 1, pid_c = pid_a + 128, pid_d = pid_b + 128;

        if (pre_512 > 0) {
            if (plo == 0) { V5MT_TAIL_PIPE(0); }
            else          { V5MT_TAIL_PIPE(1); }
        }

        if (post_rem > 0) {
            int rem_left = post_rem;
            int cr = post_start;
            #pragma clang loop unroll(disable)
            while (rem_left > 0) {
                const int take = (rem_left >= 256) ? 256 : rem_left;
                const bfloat256 h0 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){cr, 0, r, 0, 0}, dots_f8), zf8), SW_LINEAR);
                const bfloat256 h1 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){cr, 1, r, 0, 0}, dots_f8), zf8), SW_LINEAR);
                const bfloat256 h2 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){cr, 2, r, 0, 0}, dots_f8), zf8), SW_LINEAR);
                const bfloat256 h3 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b((int5){cr, 3, r, 0, 0}, dots_f8), zf8), SW_LINEAR);
                const int64 pid_p = lane_i + ((b0 + cr) >> 1);
                const bfloat128 sa = (h0.v1 + h1.v1) + (h2.v1 + h3.v1);
                const short128 wa_r = v_i16_sel_grt_i16_b(*((const short128*)&sa), tau_s, *((const short128*)&sa), z16_s);
                const short128 wa = (take < 128)
                    ? v_i16_mov_vb(wa_r, 0, z16_s, v_u16_cmp_less_b(lane_u16, (unsigned short)take), 0)
                    : wa_r;
                const int64 psca = *((const int64*)&wa);
                const int64 pa = v_i32_sel_neq_i32_b(psca, z32, m1_32, z32);
                const bool256 ba = v_i8_cmp_neq_b(*((const char256*)&pa), z8);
                tail_acc0 -= pa;
                V5MT_SQZ_PAIR2_HI(plo, dst_tail, pid_p, psca, ba);
                if (take > 128) {
                    const bfloat128 sb = (h0.v2 + h1.v2) + (h2.v2 + h3.v2);
                    const short128 wb_r = v_i16_sel_grt_i16_b(*((const short128*)&sb), tau_s, *((const short128*)&sb), z16_s);
                    const short128 wb = (take < 256)
                        ? v_i16_mov_vb(wb_r, 0, z16_s, v_u16_cmp_less_b(lane_u16, (unsigned short)(take - 128)), 0)
                        : wb_r;
                    const int64 pscb = *((const int64*)&wb);
                    const int64 pb = v_i32_sel_neq_i32_b(pscb, z32, m1_32, z32);
                    const bool256 bb = v_i8_cmp_neq_b(*((const char256*)&pb), z8);
                    tail_acc1 -= pb;
                    V5MT_SQZ_PAIR2_HI(plo, dst_tail, pid_p + 64, pscb, bb);
                }
                cr += 256;
                rem_left -= take;
            }
        }
        if (plo == 0) {
            v_i32_st_tnsr_sqz(dst_tail, s_surv_pid, 4, z32, SW_FLUSH, (bool256)0, 0);
            v_i32_st_tnsr_sqz(dst_tail, s_surv_psc, 5, z32, SW_FLUSH, (bool256)0, 0);
        } else {
            v_i32_st_tnsr_sqz(dst_tail, s_surv_pid, 6, z32, SW_FLUSH, (bool256)0, 0);
            v_i32_st_tnsr_sqz(dst_tail, s_surv_psc, 7, z32, SW_FLUSH, (bool256)0, 0);
        }
        int64 tail_acc = tail_acc0 + tail_acc1;
        V5MT_SUM_BCAST1(tail_acc, sh4, sh2, sh1);
        const int64 seg1_end  = v_i32_min_b((int64)dst_tail_x + tail_acc, S_cap_v);
        const int64 slot_next = v_i32_min_b((seg1_end + 63) & ~63, S_cap_v);
        const int64 seg1_pk   = ((int64)dst_tail_x << 16) | seg1_end;
        // Self-healing guard for quantile-scaled k_target < 512: if remaining blocks of Tile 0 yield < 128 pairs,
        // drop tau by 0x0040 (0.71x) for Tiles 1..7 so global survivors always stay comfortably >> 512!
        int64 tau_out = as_int64(th_u);
        if (k_target < V5MT_K_BLK) {
            const int64 tau_lo = v_i32_max_b(tau_out - (int64)0x0040, (int64)0x3E00);
            tau_out = v_i32_sel_less_i32_b(tail_acc, (int64)128, tau_lo, tau_out);
        }
        v5mt_write_meta(s_meta, r, lane_i, slot_next, tau_out, n_vis, 2, seg0_end, seg1_pk);
    }
}
