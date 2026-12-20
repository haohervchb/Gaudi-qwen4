// SPDX-License-Identifier: Apache-2.0
// Prefill v5.5 Direct-SCAL Gaudi2 TPC-C Kernel:
//   500K Exact 4-Head Full-Scan Shifted-Origin Quad-F8 Indexer — Tile-0 Init + 32-Bundle Scanner
//   with `SW_RD` Zero-Underflow Theorem & 4-Rotating-Pair Squeeze (`opt_pf_v5_idx_q8_init.o`).
//
// Mathematical Zero-Underflow Guarantee:
//   - Pass 0: computes exact FP32 4-head ReLU-sum -> `u = floor_f8(S(b))` (`SW_CLIP_FP | SW_RD`) in 16 KiB VLM.
//   - Pass 1: 5-bit `uchar256` binary search finds `th_u = max{u : #{floor_f8(S) >= u} >= k_tgt}` -> `tb_u = min(th_u - sub_ulp, 0x7D)`.
//   - Pass 2: 32-bundle exact `convert.f32->f8_143 (SW_CLIP_FP | SW_RD)` on `delta = S(b) - f8(tb_u)` with
//     `delta >= 0 -> max(p, 1)`, `delta < 0 -> 0`: EVERY block with `floor_f8(S(b)) >= th_u` has `delta >= +0.0`
//     and is mapped to `>= 0x01`, GUARANTEED to survive (>= k_tgt survivors on Tile 0 alone even at `sub_ulp = 0`!).
//
// Tensors (6, dim 0 fastest):
//   0 dots_f8    F8  [W, 4, Bq]      MME FP8->FP8 dot products in SRAM bank 0 (W multiple of 512)
//   1 positions  I32 [Bq]            logical query positions (< 0 => padding row)
//   2 s_surv_qid I32 [S_cap, Bq]     survivor quad IDs (`blk_id >> 2`)
//   3 s_surv_qsc I32 [S_cap, Bq]     packed quad delta-scores `(d3<<24)|(d2<<16)|(d1<<8)|d0` (F8_143 in 0x01..0x7E)
//   4 s_meta     I32 [64, Bq]        SRAM per-row state: [0]=slot0 (-1=done), [1]=neg_tau, [2]=n_vis, [3]=n_seg, [4]=seg0
//   5 blk_ids    I32 [512, Bq]       output block IDs (written iff n_vis <= 512)
// SRFs (2):
//   S0 int b0     (starting block index of Tile 0, multiple of 512)
//   S1 int flags  (bits[1:0] seed_w: 0=8192, 1=4096, 2=16384, 3=2048;
//                  bit[2]    strided seed across Tile 0;
//                  bits[5:4] sub_ulp: 0=>0, 1=>1, 2=>2, 3=>0;
//                  bits[17:8] k_target: 0=>512)
// Grid: dim 1 = row r in [0 .. Bq) -> add_tpc(..., Bq, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

#define V5QI_MAX_VEC 64  // 64 * 256 = 16,384 seed blocks (16 KiB VLM)
#define V5QI_K_BLK   512

__local__ uchar256 v5qi_sc[V5QI_MAX_VEC];

#define V5QI_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                       \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                      \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                        \
} while (0)

#define V5QI_SUM_BCAST3(V0, V1, V2, SH4, SH2, SH1) do {                                              \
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

#define V5QI_BKT3_ACC(U, B1, B2, B3) do {                                                            \
    (B1) = v_u8_add_vb((B1), (unsigned char)1u, 0, (B1), v_u8_cmp_geq_b((U), (unsigned char)0x20u), 0); \
    (B2) = v_u8_add_vb((B2), (unsigned char)1u, 0, (B2), v_u8_cmp_geq_b((U), (unsigned char)0x40u), 0); \
    (B3) = v_u8_add_vb((B3), (unsigned char)1u, 0, (B3), v_u8_cmp_geq_b((U), (unsigned char)0x60u), 0); \
} while (0)

#define V5QI_SQZ_RESET2(P) do { \
    if ((P) == 0)      { reset_sqz_cntr(0, 0); reset_sqz_cntr(1, 0); } \
    else if ((P) == 1) { reset_sqz_cntr(2, 0); reset_sqz_cntr(3, 0); } \
    else if ((P) == 2) { reset_sqz_cntr(4, 0); reset_sqz_cntr(5, 0); } \
    else               { reset_sqz_cntr(6, 0); reset_sqz_cntr(7, 0); } \
} while (0)

#define V5QI_SQZ_PAIR2(P, DST, TQID, TQSC, VQID, VQSC, BM) do { \
    if ((P) == 0)      { v_i32_st_tnsr_sqz((DST), (TQID), 0, (VQID), 0, (BM), 0); v_i32_st_tnsr_sqz((DST), (TQSC), 1, (VQSC), 0, (BM), 0); } \
    else if ((P) == 1) { v_i32_st_tnsr_sqz((DST), (TQID), 2, (VQID), 0, (BM), 0); v_i32_st_tnsr_sqz((DST), (TQSC), 3, (VQSC), 0, (BM), 0); } \
    else if ((P) == 2) { v_i32_st_tnsr_sqz((DST), (TQID), 4, (VQID), 0, (BM), 0); v_i32_st_tnsr_sqz((DST), (TQSC), 5, (VQSC), 0, (BM), 0); } \
    else               { v_i32_st_tnsr_sqz((DST), (TQID), 6, (VQID), 0, (BM), 0); v_i32_st_tnsr_sqz((DST), (TQSC), 7, (VQSC), 0, (BM), 0); } \
} while (0)

#define V5QI_SQZ_FLUSH2(P, DST, TQID, TQSC) do { \
    if ((P) == 0)      { v_i32_st_tnsr_sqz((DST), (TQID), 0, (int64)0, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((DST), (TQSC), 1, (int64)0, SW_FLUSH, (bool256)0, 0); } \
    else if ((P) == 1) { v_i32_st_tnsr_sqz((DST), (TQID), 2, (int64)0, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((DST), (TQSC), 3, (int64)0, SW_FLUSH, (bool256)0, 0); } \
    else if ((P) == 2) { v_i32_st_tnsr_sqz((DST), (TQID), 4, (int64)0, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((DST), (TQSC), 5, (int64)0, SW_FLUSH, (bool256)0, 0); } \
    else               { v_i32_st_tnsr_sqz((DST), (TQID), 6, (int64)0, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((DST), (TQSC), 7, (int64)0, SW_FLUSH, (bool256)0, 0); } \
} while (0)

#define V5QI_SQZ_QUAD2_GEQ(P0, P1, SQZ_P) do {                                                       \
    const char256 wa = v_i8_sel_geq_i8_b((P0), z8, v_i8_max_b((P0), one8), z8);                      \
    const char256 wb = v_i8_sel_geq_i8_b((P1), z8, v_i8_max_b((P1), one8), z8);                      \
    const int64 qsca = *((const int64*)&wa), qscb = *((const int64*)&wb);                            \
    const int64 pa = v_i32_sel_eq_i32_b(qsca, 0, qsca, m1_32);                                       \
    const int64 pb = v_i32_sel_eq_i32_b(qscb, 0, qscb, m1_32);                                       \
    const bool256 ba = v_i8_cmp_neq_b(*((const char256*)&pa), (char)0);                              \
    const bool256 bb = v_i8_cmp_neq_b(*((const char256*)&pb), (char)0);                              \
    surv -= (pa + pb);                                                                               \
    V5QI_SQZ_PAIR2((SQZ_P), dst_r, s_surv_qid, s_surv_qsc, qid_a, qsca, ba);                         \
    V5QI_SQZ_PAIR2((SQZ_P), dst_r, s_surv_qid, s_surv_qsc, qid_b, qscb, bb);                         \
    qid_a += 128; qid_b += 128;                                                                      \
} while (0)

#define V5QI_LOOP512_Q8(SQZ_P) do {                                                                  \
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
    ac0 = v_f8_add_b(ac0, neg_tau);              ac1 = v_f8_add_b(ac1, neg_tau);                     \
    minifloat256 mf0 = convert_float256_to_minifloat256(ac0, SW_CLIP_FP | SW_RD);                    \
    minifloat256 mf1 = convert_float256_to_minifloat256(ac1, SW_CLIP_FP | SW_RD);                    \
    char256 p0 = *((const char256*)&mf0);                                                            \
    char256 p1 = *((const char256*)&mf1);                                                            \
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
            n0 = v_f8_add_b(n0, ma1); n1 = v_f8_add_b(n1, mb1);                                      \
            const char256 wa = v_i8_sel_geq_i8_b(p0, z8, v_i8_max_b(p0, one8), z8);                  \
            const char256 wb = v_i8_sel_geq_i8_b(p1, z8, v_i8_max_b(p1, one8), z8);                  \
            n0 = v_f8_add_b(n0, ma2); n1 = v_f8_add_b(n1, mb2);                                      \
            const int64 qsca = *((const int64*)&wa), qscb = *((const int64*)&wb);                    \
            const int64 pa = v_i32_sel_eq_i32_b(qsca, 0, qsca, m1_32);                               \
            const int64 pb = v_i32_sel_eq_i32_b(qscb, 0, qscb, m1_32);                               \
            n0 = v_f8_add_b(n0, ma3); n1 = v_f8_add_b(n1, mb3);                                      \
            const bool256 ba = v_i8_cmp_neq_b(*((const char256*)&pa), (char)0);                      \
            const bool256 bb = v_i8_cmp_neq_b(*((const char256*)&pb), (char)0);                      \
            n0 = v_f8_add_b(n0, neg_tau); n1 = v_f8_add_b(n1, neg_tau);                              \
            surv -= (pa + pb);                                                                       \
            V5QI_SQZ_PAIR2((SQZ_P), dst_r, s_surv_qid, s_surv_qsc, qid_a, qsca, ba);                 \
            V5QI_SQZ_PAIR2((SQZ_P), dst_r, s_surv_qid, s_surv_qsc, qid_b, qscb, bb);                 \
            qid_a += 128; qid_b += 128;                                                              \
            const minifloat256 f0 = convert_float256_to_minifloat256(n0, SW_CLIP_FP | SW_RD);        \
            const minifloat256 f1 = convert_float256_to_minifloat256(n1, SW_CLIP_FP | SW_RD);        \
            p0 = *((const char256*)&f0);                                                             \
            p1 = *((const char256*)&f1);                                                             \
        }                                                                                            \
        float256 f0 = convert_minifloat256_to_float256(v_f8_max_b(a0, zf8), 0);                      \
        float256 f1 = convert_minifloat256_to_float256(v_f8_max_b(b0v, zf8), 0);                     \
        f0 = v_f8_add_b(f0, v_f8_max_b(a1, zf8)); f1 = v_f8_add_b(f1, v_f8_max_b(b1v, zf8));         \
        f0 = v_f8_add_b(f0, v_f8_max_b(a2, zf8)); f1 = v_f8_add_b(f1, v_f8_max_b(b2v, zf8));         \
        f0 = v_f8_add_b(f0, v_f8_max_b(a3, zf8)); f1 = v_f8_add_b(f1, v_f8_max_b(b3v, zf8));         \
        f0 = v_f8_add_b(f0, neg_tau);             f1 = v_f8_add_b(f1, neg_tau);                      \
        V5QI_SQZ_QUAD2_GEQ(p0, p1, (SQZ_P));                                                         \
        mf0 = convert_float256_to_minifloat256(f0, SW_CLIP_FP | SW_RD);                              \
        mf1 = convert_float256_to_minifloat256(f1, SW_CLIP_FP | SW_RD);                              \
        p0 = *((const char256*)&mf0);                                                                \
        p1 = *((const char256*)&mf1);                                                                \
    }                                                                                                \
    V5QI_SQZ_QUAD2_GEQ(p0, p1, (SQZ_P));                                                             \
} while (0)

static inline void v5qi_write_meta(tensor s_meta, int r, int64 lane_i,
                                   int64 slot0_v, int64 ntau_v, int n_vis, int n_seg, int64 seg0_pk) {
    int64 mv = ntau_v;
    mv = v_i32_sel_eq_i32_b(lane_i, (int64)0, slot0_v, mv);
    mv = v_i32_sel_eq_i32_b(lane_i, (int64)2, (int64)n_vis, mv);
    mv = v_i32_sel_eq_i32_b(lane_i, (int64)3, (int64)n_seg, mv);
    mv = v_i32_sel_eq_i32_b(lane_i, (int64)4, seg0_pk, mv);
    mv = v_i32_sel_eq_i32_b(lane_i, (int64)5, (int64)0, mv);
    v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, s_meta, mv, 5, 0);
}

void main(tensor dots_f8, tensor positions, tensor s_surv_qid, tensor s_surv_qsc, tensor s_meta, tensor blk_ids,
          int b0, int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int W     = get_dim_size(dots_f8, 0);
    const int S_cap = get_dim_size(s_surv_qid, 0);
    const int64 S_cap_v = (int64)S_cap;

    int seed_w = 8192;
    const int smode = flags & 3;
    if (smode == 1)      seed_w = 4096;
    else if (smode == 2) seed_w = 16384;
    else if (smode == 3) seed_w = 2048;
    if (seed_w > W) seed_w = W;

    const int strided = (flags >> 2) & 1;
    const int sub_sel = (flags >> 4) & 3;
    const int sub_ulp = (sub_sel == 1) ? 1 : ((sub_sel == 2) ? 2 : 0);
    const int k_raw   = (flags >> 8) & 0x3FF;
    const int k_tgt   = (k_raw > 0) ? k_raw : V5QI_K_BLK;

    const int64 lane_i  = (int64)V_LANE_ID_32;
    const uint64 lanes_u = (uint64)lane_i;
    const uint64 l8_u   = lanes_u & 7u;
    const uint64 sh4_u  = ((l8_u ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 sh2_u  = ((l8_u ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 sh1_u  = ((l8_u ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4  = *((const uchar256*)&sh4_u);
    const uchar256 sh2  = *((const uchar256*)&sh2_u);
    const uchar256 sh1  = *((const uchar256*)&sh1_u);
    const uchar256 lane_u8 = read_lane_id_1b_b();

    const minifloat256 zf8 = (minifloat256)0;
    const int64    z32     = (int64)0;
    const int64    m1_32   = (int64)-1;
    const char256  z8      = (char256)0;
    const char256  one8    = (char256)1;
    const uchar256 zu8     = (uchar256)0u;
    const int64    target_v = (int64)k_tgt;
    const uint64   sub_u    = (uint64)sub_ulp;
    const int64    qid_0    = lane_i + (b0 >> 2);

    int sqz_id = 0;
    int pos_c = s_i32_ld_g((__global__ int*)gen_addr((int5){start[1], 0, 0, 0, 0}, positions));

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = pos_c;
        if (r + 1 < end[1]) {
            pos_c = s_i32_ld_g((__global__ int*)gen_addr((int5){r + 1, 0, 0, 0, 0}, positions));
        }
        if (pos < 0) {
            v5qi_write_meta(s_meta, r, lane_i, m1_32, z32, 0, 0, z32);
            continue;
        }
        const int n_vis = (pos + 1) >> 2;
        if (n_vis <= V5QI_K_BLK) {
            #pragma clang loop unroll(disable)
            for (int k = 0; k < 512; k += 64) {
                const int64 idx = lane_i + k;
                v_i32_st_tnsr((int5){k, r, 0, 0, 0}, blk_ids, v_i32_sel_less_i32_b(idx, n_vis, idx, m1_32));
            }
            v5qi_write_meta(s_meta, r, lane_i, m1_32, z32, n_vis, 0, z32);
            continue;
        }

        int n_tile_vis = n_vis - b0;
        if (n_tile_vis <= 0) {
            v5qi_write_meta(s_meta, r, lane_i, z32, z32, n_vis, 1, z32);
            continue;
        }
        if (n_tile_vis > W) n_tile_vis = W;

        int seed_base = (n_tile_vis > seed_w) ? ((n_tile_vis - seed_w) & ~1023) : 0;
        int n_seed    = (n_tile_vis >= seed_base + seed_w) ? seed_w : (n_tile_vis & ~1023);
        int step_2    = 256;
        if (strided && n_tile_vis >= seed_w * 2) {
            seed_base = 0;
            n_seed = seed_w;
            step_2 = ((n_tile_vis >> 9) / (seed_w >> 9)) * 512 - 256;
        }
        const int seed_512 = n_seed >> 9;
        const int n_vecs   = seed_512 << 1;

        // Pass 0: 1-Iter SW-Pipelined 23-Bundle FP32 4H ReLU-Sum -> `floor_f8(S)` (`SW_CLIP_FP | SW_RD`)!
        uint64 nt_u = (uint64)0u;
        if (seed_512 >= 2) {
            int5 d0 = (int5){seed_base, 0, r, 0, 0}, d1 = (int5){seed_base, 1, r, 0, 0};
            int5 d2 = (int5){seed_base, 2, r, 0, 0}, d3 = (int5){seed_base, 3, r, 0, 0};
            minifloat256 a0 = v_f8_ld_tnsr_b(d0, dots_f8), a1 = v_f8_ld_tnsr_b(d1, dots_f8);
            minifloat256 a2 = v_f8_ld_tnsr_b(d2, dots_f8), a3 = v_f8_ld_tnsr_b(d3, dots_f8);
            d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;
            minifloat256 b0v = v_f8_ld_tnsr_b(d0, dots_f8), b1v = v_f8_ld_tnsr_b(d1, dots_f8);
            minifloat256 b2v = v_f8_ld_tnsr_b(d2, dots_f8), b3v = v_f8_ld_tnsr_b(d3, dots_f8);
            d0[0] += step_2; d1[0] += step_2; d2[0] += step_2; d3[0] += step_2;
            float256 ac0 = convert_minifloat256_to_float256(v_f8_max_b(a0, zf8), 0);
            float256 ac1 = convert_minifloat256_to_float256(v_f8_max_b(b0v, zf8), 0);
            ac0 = v_f8_add_b(ac0, v_f8_max_b(a1, zf8)); ac1 = v_f8_add_b(ac1, v_f8_max_b(b1v, zf8));
            ac0 = v_f8_add_b(ac0, v_f8_max_b(a2, zf8)); ac1 = v_f8_add_b(ac1, v_f8_max_b(b2v, zf8));
            ac0 = v_f8_add_b(ac0, v_f8_max_b(a3, zf8)); ac1 = v_f8_add_b(ac1, v_f8_max_b(b3v, zf8));
            a0 = v_f8_ld_tnsr_b(d0, dots_f8); a1 = v_f8_ld_tnsr_b(d1, dots_f8);
            a2 = v_f8_ld_tnsr_b(d2, dots_f8); a3 = v_f8_ld_tnsr_b(d3, dots_f8);
            d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;
            b0v = v_f8_ld_tnsr_b(d0, dots_f8); b1v = v_f8_ld_tnsr_b(d1, dots_f8);
            b2v = v_f8_ld_tnsr_b(d2, dots_f8); b3v = v_f8_ld_tnsr_b(d3, dots_f8);
            d0[0] += step_2; d1[0] += step_2; d2[0] += step_2; d3[0] += step_2;
            minifloat256 pf0 = convert_float256_to_minifloat256(ac0, SW_CLIP_FP | SW_RD);
            minifloat256 pf1 = convert_float256_to_minifloat256(ac1, SW_CLIP_FP | SW_RD);
            int out_v = 0;
            const int n_p0 = seed_512 - 2;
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
                d0[0] += step_2; d1[0] += step_2; d2[0] += step_2; d3[0] += step_2;
                float256 n0 = convert_minifloat256_to_float256(ma0, 0);
                float256 n1 = convert_minifloat256_to_float256(mb0, 0);
                v5qi_sc[out_v + 0] = *((const uchar256*)&pf0);
                n0 = v_f8_add_b(n0, ma1); n1 = v_f8_add_b(n1, mb1);
                v5qi_sc[out_v + 1] = *((const uchar256*)&pf1);
                out_v += 2;
                n0 = v_f8_add_b(n0, ma2); n1 = v_f8_add_b(n1, mb2);
                n0 = v_f8_add_b(n0, ma3); n1 = v_f8_add_b(n1, mb3);
                pf0 = convert_float256_to_minifloat256(n0, SW_CLIP_FP | SW_RD);
                pf1 = convert_float256_to_minifloat256(n1, SW_CLIP_FP | SW_RD);
            }
            v5qi_sc[out_v + 0] = *((const uchar256*)&pf0);
            v5qi_sc[out_v + 1] = *((const uchar256*)&pf1);
            out_v += 2;
            {
                float256 n0 = convert_minifloat256_to_float256(v_f8_max_b(a0, zf8), 0);
                float256 n1 = convert_minifloat256_to_float256(v_f8_max_b(b0v, zf8), 0);
                n0 = v_f8_add_b(n0, v_f8_max_b(a1, zf8)); n1 = v_f8_add_b(n1, v_f8_max_b(b1v, zf8));
                n0 = v_f8_add_b(n0, v_f8_max_b(a2, zf8)); n1 = v_f8_add_b(n1, v_f8_max_b(b2v, zf8));
                n0 = v_f8_add_b(n0, v_f8_max_b(a3, zf8)); n1 = v_f8_add_b(n1, v_f8_max_b(b3v, zf8));
                const minifloat256 f0 = convert_float256_to_minifloat256(n0, SW_CLIP_FP | SW_RD);
                const minifloat256 f1 = convert_float256_to_minifloat256(n1, SW_CLIP_FP | SW_RD);
                v5qi_sc[out_v + 0] = *((const uchar256*)&f0);
                v5qi_sc[out_v + 1] = *((const uchar256*)&f1);
            }

            // Pass 1: 7-Bit 4-Way Ping-Pong `uchar256` Binary Search (`bit = 6..0`, 10 bundles/4 vecs!)
            uint64 th_u = (uint64)0u;
            #pragma clang loop unroll(disable)
            for (int bit = 6; bit >= 0; --bit) {
                const uint64 mid_32  = th_u | ((uint64)1u << bit);
                const uint64 mid_rep = mid_32 * (uint64)0x01010101u;
                const uchar256 mid8  = *((const uchar256*)&mid_rep);

                uchar256 c0 = zu8, c1 = zu8, c2 = zu8, c3 = zu8;
                uchar256 k0 = v5qi_sc[0], k1 = v5qi_sc[1], k2 = v5qi_sc[2], k3 = v5qi_sc[3];
                #pragma clang loop unroll(disable)
                for (int v = 4; v < n_vecs; v += 4) {
                    c0 = v_u8_add_vb(c0, (unsigned char)1u, 0, c0, v_u8_cmp_geq_b(k0, mid8), 0); k0 = v5qi_sc[v + 0];
                    c1 = v_u8_add_vb(c1, (unsigned char)1u, 0, c1, v_u8_cmp_geq_b(k1, mid8), 0); k1 = v5qi_sc[v + 1];
                    c2 = v_u8_add_vb(c2, (unsigned char)1u, 0, c2, v_u8_cmp_geq_b(k2, mid8), 0); k2 = v5qi_sc[v + 2];
                    c3 = v_u8_add_vb(c3, (unsigned char)1u, 0, c3, v_u8_cmp_geq_b(k3, mid8), 0); k3 = v5qi_sc[v + 3];
                }
                c0 = v_u8_add_vb(c0, (unsigned char)1u, 0, c0, v_u8_cmp_geq_b(k0, mid8), 0);
                c1 = v_u8_add_vb(c1, (unsigned char)1u, 0, c1, v_u8_cmp_geq_b(k1, mid8), 0);
                c2 = v_u8_add_vb(c2, (unsigned char)1u, 0, c2, v_u8_cmp_geq_b(k2, mid8), 0);
                c3 = v_u8_add_vb(c3, (unsigned char)1u, 0, c3, v_u8_cmp_geq_b(k3, mid8), 0);
                const int256 rw = convert_uchar256_to_int256((c0 + c1) + (c2 + c3), 0);
                int64 cnt = (rw.v1 + rw.v2) + (rw.v3 + rw.v4);
                V5QI_SUM_BCAST1(cnt, sh4, sh2, sh1);
                th_u = v_u32_mov_vb(mid_32, 0, th_u, v_i32_cmp_geq_b(cnt, target_v), 0);
            }
            const uint64 tb_raw = v_u32_sel_grt_u32_b(th_u, sub_u, th_u - sub_u, (uint64)0u);
            const uint64 tb_u   = v_u32_min_b(tb_raw, (uint64)0x7Du);
            nt_u = v_u32_sel_grt_u32_b(tb_u, (uint64)0u, tb_u | (uint64)0x80u, (uint64)0u);
        }

        // Pass 2: Single-Pass Exact Shifted-Origin Quad-F8 Scan of ALL `W` blocks of Tile 0!
        const uint64 nt_rep = nt_u * (uint64)0x01010101u;
        const minifloat256 neg_tau = *((const minifloat256*)&nt_rep);

        const int full_512 = n_tile_vis >> 9;
        int rem_blk = n_tile_vis & 511;
        int c_rem   = full_512 << 9;

        const int p = sqz_id++ & 3;
        const int5 dst_r = (int5){0, r, 0, 0, 0};
        V5QI_SQZ_RESET2(p);

        int64 surv  = z32;
        int64 qid_a = qid_0;
        int64 qid_b = qid_0 + 64;

        if (full_512 > 0) {
            if (p == 0)      { V5QI_LOOP512_Q8(0); }
            else if (p == 1) { V5QI_LOOP512_Q8(1); }
            else if (p == 2) { V5QI_LOOP512_Q8(2); }
            else             { V5QI_LOOP512_Q8(3); }
        }

        if (rem_blk > 0) {
            int64 qid_lin = lane_i + ((b0 + c_rem) >> 2);
            #pragma clang loop unroll(disable)
            while (rem_blk > 0) {
                const int take = (rem_blk >= 256) ? 256 : rem_blk;
                float256 ac = convert_minifloat256_to_float256(v_f8_max_b(v_f8_ld_tnsr_b((int5){c_rem, 0, r, 0, 0}, dots_f8), zf8), 0);
                ac = v_f8_add_b(ac, v_f8_max_b(v_f8_ld_tnsr_b((int5){c_rem, 1, r, 0, 0}, dots_f8), zf8));
                ac = v_f8_add_b(ac, v_f8_max_b(v_f8_ld_tnsr_b((int5){c_rem, 2, r, 0, 0}, dots_f8), zf8));
                ac = v_f8_add_b(ac, v_f8_max_b(v_f8_ld_tnsr_b((int5){c_rem, 3, r, 0, 0}, dots_f8), zf8));
                ac = v_f8_add_b(ac, neg_tau);
                const minifloat256 mf = convert_float256_to_minifloat256(ac, SW_CLIP_FP | SW_RD);
                const char256 pc = *((const char256*)&mf);
                const char256 wa_r = v_i8_sel_geq_i8_b(pc, z8, v_i8_max_b(pc, one8), z8);
                const char256 wa = (take < 256)
                    ? v_i8_mov_vb(wa_r, 0, z8, v_u8_cmp_less_b(lane_u8, (unsigned char)take), 0)
                    : wa_r;
                const int64 qsca = *((const int64*)&wa);
                const int64 pa   = v_i32_sel_neq_i32_b(qsca, z32, m1_32, z32);
                const bool256 ba = v_i8_cmp_neq_b(*((const char256*)&pa), z8);
                surv -= pa;
                V5QI_SQZ_PAIR2(p, dst_r, s_surv_qid, s_surv_qsc, qid_lin, qsca, ba);
                qid_lin += 64;
                c_rem += 256;
                rem_blk -= take;
            }
        }

        V5QI_SQZ_FLUSH2(p, dst_r, s_surv_qid, s_surv_qsc);
        V5QI_SUM_BCAST1(surv, sh4, sh2, sh1);
        const int64 seg0_end   = v_i32_min_b(surv, S_cap_v);
        const int64 next_slot0 = v_i32_min_b((seg0_end + 63) & ~63, S_cap_v);
        v5qi_write_meta(s_meta, r, lane_i, next_slot0, as_int64(nt_u), n_vis, 1, seg0_end);
    }
}
