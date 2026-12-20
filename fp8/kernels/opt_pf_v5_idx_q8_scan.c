// SPDX-License-Identifier: Apache-2.0
// Prefill v5.5 Direct-SCAL Gaudi2 TPC-C Kernel:
//   500K Exact 4-Head Full-Scan Shifted-Origin Quad-F8 Indexer — Unified 31-Bundle Scanner
//   with Pure-VRF Zero-Overflow `S_cap` Guard (`opt_pf_v5_idx_q8_scan.o`).
//
// Tensors (4, dim 0 fastest):
//   0 dots_f8    F8  [W, 4, Bq]      MME FP8->FP8 dot products in SRAM bank b (W multiple of 512)
//   1 s_surv_qid I32 [S_cap, Bq]     survivor quad IDs (`blk_id >> 2`)
//   2 s_surv_qsc I32 [S_cap, Bq]     packed quad delta-scores `(d3<<24)|(d2<<16)|(d1<<8)|d0` (F8_143 in 0x01..0x7E; 0=dead)
//   3 s_meta     I32 [64, Bq]        SRAM per-row state: [0]=slot0 (-1=done), [1]=neg_tau_byte, [2]=n_vis, [3]=n_seg, [4+k]=(st<<16)|en
// SRFs (2):
//   S0 int b0       (starting block index of this tile, multiple of 512)
//   S1 int seg_idx  (segment slot index to write into `s_meta[4 + seg_idx]`)
// Grid: dim 1 = row r in [0 .. Bq) -> add_tpc(..., Bq, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

#define V5QS_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                       \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                      \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                        \
} while (0)

#define V5QS_SQZ_RESET2(P) do { \
    if ((P) == 0) { reset_sqz_cntr(0, 0); reset_sqz_cntr(1, 0); } \
    else if ((P) == 1) { reset_sqz_cntr(2, 0); reset_sqz_cntr(3, 0); } \
    else if ((P) == 2) { reset_sqz_cntr(4, 0); reset_sqz_cntr(5, 0); } \
    else { reset_sqz_cntr(6, 0); reset_sqz_cntr(7, 0); } \
} while (0)

#define V5QS_SQZ_PAIR2(P, DST, TQID, TQSC, VQID, VQSC, BM) do { \
    if ((P) == 0) { v_i32_st_tnsr_sqz((DST), (TQID), 0, (VQID), 0, (BM), 0); v_i32_st_tnsr_sqz((DST), (TQSC), 1, (VQSC), 0, (BM), 0); } \
    else if ((P) == 1) { v_i32_st_tnsr_sqz((DST), (TQID), 2, (VQID), 0, (BM), 0); v_i32_st_tnsr_sqz((DST), (TQSC), 3, (VQSC), 0, (BM), 0); } \
    else if ((P) == 2) { v_i32_st_tnsr_sqz((DST), (TQID), 4, (VQID), 0, (BM), 0); v_i32_st_tnsr_sqz((DST), (TQSC), 5, (VQSC), 0, (BM), 0); } \
    else { v_i32_st_tnsr_sqz((DST), (TQID), 6, (VQID), 0, (BM), 0); v_i32_st_tnsr_sqz((DST), (TQSC), 7, (VQSC), 0, (BM), 0); } \
} while (0)

#define V5QS_SQZ_FLUSH2(P, DST, TQID, TQSC) do { \
    if ((P) == 0) { v_i32_st_tnsr_sqz((DST), (TQID), 0, (int64)0, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((DST), (TQSC), 1, (int64)0, SW_FLUSH, (bool256)0, 0); } \
    else if ((P) == 1) { v_i32_st_tnsr_sqz((DST), (TQID), 2, (int64)0, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((DST), (TQSC), 3, (int64)0, SW_FLUSH, (bool256)0, 0); } \
    else if ((P) == 2) { v_i32_st_tnsr_sqz((DST), (TQID), 4, (int64)0, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((DST), (TQSC), 5, (int64)0, SW_FLUSH, (bool256)0, 0); } \
    else { v_i32_st_tnsr_sqz((DST), (TQID), 6, (int64)0, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((DST), (TQSC), 7, (int64)0, SW_FLUSH, (bool256)0, 0); } \
} while (0)

#define V5QS_SQZ_QUAD2_OK(P0, P1, SQZ_P) do {                                                        \
    const char256 wa = v_i8_max_b((P0), (char)0);                                                    \
    const char256 wb = v_i8_max_b((P1), (char)0);                                                    \
    const int64 qsca = *((const int64*)&wa), qscb = *((const int64*)&wb);                            \
    const int64 pa = v_i32_sel_eq_i32_b(qsca, 0, qsca, ok32);                                        \
    const int64 pb = v_i32_sel_eq_i32_b(qscb, 0, qscb, ok32);                                        \
    const bool256 ba = v_i8_cmp_neq_b(*((const char256*)&pa), (char)0);                              \
    const bool256 bb = v_i8_cmp_neq_b(*((const char256*)&pb), (char)0);                              \
    surv -= (pa + pb);                                                                               \
    V5QS_SQZ_PAIR2((SQZ_P), dst_r, s_surv_qid, s_surv_qsc, qid_a, qsca, ba);                         \
    V5QS_SQZ_PAIR2((SQZ_P), dst_r, s_surv_qid, s_surv_qsc, qid_b, qscb, bb);                         \
    qid_a += 128; qid_b += 128;                                                                      \
} while (0)

// Unified 31-bundle zero-spill pipelined scanner for BOTH fast (`rem_cap >= 128*full_512`: 1 chunk, ok32=-1)
// and guarded (`rem_cap < 128*full_512`: `first_safe` then `step_chunk` chunks with pure-VRF `ok32`).
#define V5QS_SCAN_ALL(SQZ_P) do {                                                                    \
    int5 d0 = (int5){0, 0, r, 0, 0}, d1 = (int5){0, 1, r, 0, 0};                                     \
    int5 d2 = (int5){0, 2, r, 0, 0}, d3 = (int5){0, 3, r, 0, 0};                                     \
    int iters_left = full_512;                                                                       \
    const int first_safe = rem_cap >> 7;                                                             \
    const int step_chunk = (rem_cap >= 2048) ? 4 : 1;                                                \
    int is_first = (first_safe > 0);                                                                 \
    _Pragma("clang loop unroll(disable)")                                                            \
    while (iters_left > 0) {                                                                         \
        int n_run;                                                                                   \
        int64 ok32;                                                                                  \
        if (is_first) {                                                                              \
            n_run = (iters_left <= first_safe) ? iters_left : first_safe;                            \
            ok32 = m1_32;                                                                            \
            is_first = 0;                                                                            \
        } else {                                                                                     \
            n_run = (iters_left <= step_chunk) ? iters_left : step_chunk;                            \
            int64 sv__ = surv;                                                                       \
            V5QS_SUM_BCAST1(sv__, sh4, sh2, sh1);                                                    \
            ok32 = v_i32_sel_leq_i32_b(sv__ + (int64)(n_run << 7), rem_v, m1_32, z32);               \
        }                                                                                            \
        iters_left -= n_run;                                                                         \
        minifloat256 a0 = v_f8_ld_tnsr_b(d0, dots_f8), a1 = v_f8_ld_tnsr_b(d1, dots_f8);             \
        minifloat256 a2 = v_f8_ld_tnsr_b(d2, dots_f8), a3 = v_f8_ld_tnsr_b(d3, dots_f8);             \
        d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;                                      \
        minifloat256 b0v = v_f8_ld_tnsr_b(d0, dots_f8), b1v = v_f8_ld_tnsr_b(d1, dots_f8);           \
        minifloat256 b2v = v_f8_ld_tnsr_b(d2, dots_f8), b3v = v_f8_ld_tnsr_b(d3, dots_f8);           \
        d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;                                      \
        float256 ac0 = convert_minifloat256_to_float256(v_f8_max_b(a0, zf8), 0);                     \
        float256 ac1 = convert_minifloat256_to_float256(v_f8_max_b(b0v, zf8), 0);                    \
        ac0 = v_f8_add_b(ac0, v_f8_max_b(a1, zf8));  ac1 = v_f8_add_b(ac1, v_f8_max_b(b1v, zf8));    \
        ac0 = v_f8_add_b(ac0, v_f8_max_b(a2, zf8));  ac1 = v_f8_add_b(ac1, v_f8_max_b(b2v, zf8));    \
        ac0 = v_f8_add_b(ac0, v_f8_max_b(a3, zf8));  ac1 = v_f8_add_b(ac1, v_f8_max_b(b3v, zf8));    \
        ac0 = v_f8_add_b(ac0, neg_tau);              ac1 = v_f8_add_b(ac1, neg_tau);                 \
        minifloat256 mf0 = convert_float256_to_minifloat256(ac0, SW_CLIP_FP | SW_RU);                \
        minifloat256 mf1 = convert_float256_to_minifloat256(ac1, SW_CLIP_FP | SW_RU);                \
        char256 p0 = *((const char256*)&mf0);                                                        \
        char256 p1 = *((const char256*)&mf1);                                                        \
        if (n_run >= 2) {                                                                            \
            a0 = v_f8_ld_tnsr_b(d0, dots_f8); a1 = v_f8_ld_tnsr_b(d1, dots_f8);                      \
            a2 = v_f8_ld_tnsr_b(d2, dots_f8); a3 = v_f8_ld_tnsr_b(d3, dots_f8);                      \
            d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;                                  \
            b0v = v_f8_ld_tnsr_b(d0, dots_f8); b1v = v_f8_ld_tnsr_b(d1, dots_f8);                    \
            b2v = v_f8_ld_tnsr_b(d2, dots_f8); b3v = v_f8_ld_tnsr_b(d3, dots_f8);                    \
            d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;                                  \
            const int n_pipe = n_run - 2;                                                            \
            _Pragma("clang loop unroll(disable)")                                                    \
            for (int t = 0; t < n_pipe; ++t) {                                                       \
                const minifloat256 ma0 = v_f8_max_b(a0, zf8); a0 = v_f8_ld_tnsr_b(d0, dots_f8);      \
                const minifloat256 ma1 = v_f8_max_b(a1, zf8); a1 = v_f8_ld_tnsr_b(d1, dots_f8);      \
                const minifloat256 ma2 = v_f8_max_b(a2, zf8); a2 = v_f8_ld_tnsr_b(d2, dots_f8);      \
                const minifloat256 ma3 = v_f8_max_b(a3, zf8); a3 = v_f8_ld_tnsr_b(d3, dots_f8);      \
                d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;                              \
                const minifloat256 mb0 = v_f8_max_b(b0v, zf8); b0v = v_f8_ld_tnsr_b(d0, dots_f8);    \
                const minifloat256 mb1 = v_f8_max_b(b1v, zf8); b1v = v_f8_ld_tnsr_b(d1, dots_f8);    \
                const minifloat256 mb2 = v_f8_max_b(b2v, zf8); b2v = v_f8_ld_tnsr_b(d2, dots_f8);    \
                const minifloat256 mb3 = v_f8_max_b(b3v, zf8); b3v = v_f8_ld_tnsr_b(d3, dots_f8);    \
                d0[0] += 256; d1[0] += 256; d2[0] += 256; d3[0] += 256;                              \
                float256 n0 = convert_minifloat256_to_float256(ma0, 0);                              \
                float256 n1 = convert_minifloat256_to_float256(mb0, 0);                              \
                n0 = v_f8_add_b(n0, ma1); n1 = v_f8_add_b(n1, mb1);                                  \
                const char256 wa = v_i8_max_b(p0, (char)0);                                          \
                const char256 wb = v_i8_max_b(p1, (char)0);                                          \
                n0 = v_f8_add_b(n0, ma2); n1 = v_f8_add_b(n1, mb2);                                  \
                const int64 qsca = *((const int64*)&wa), qscb = *((const int64*)&wb);                \
                const int64 pa = v_i32_sel_eq_i32_b(qsca, 0, qsca, ok32);                            \
                const int64 pb = v_i32_sel_eq_i32_b(qscb, 0, qscb, ok32);                            \
                n0 = v_f8_add_b(n0, ma3); n1 = v_f8_add_b(n1, mb3);                                  \
                const bool256 ba = v_i8_cmp_neq_b(*((const char256*)&pa), (char)0);                  \
                const bool256 bb = v_i8_cmp_neq_b(*((const char256*)&pb), (char)0);                  \
                n0 = v_f8_add_b(n0, neg_tau); n1 = v_f8_add_b(n1, neg_tau);                          \
                surv -= (pa + pb);                                                                   \
                V5QS_SQZ_PAIR2((SQZ_P), dst_r, s_surv_qid, s_surv_qsc, qid_a, qsca, ba);             \
                V5QS_SQZ_PAIR2((SQZ_P), dst_r, s_surv_qid, s_surv_qsc, qid_b, qscb, bb);             \
                qid_a += 128; qid_b += 128;                                                          \
                const minifloat256 f0 = convert_float256_to_minifloat256(n0, SW_CLIP_FP | SW_RU);    \
                const minifloat256 f1 = convert_float256_to_minifloat256(n1, SW_CLIP_FP | SW_RU);    \
                p0 = *((const char256*)&f0);                                                         \
                p1 = *((const char256*)&f1);                                                         \
            }                                                                                        \
            float256 f0 = convert_minifloat256_to_float256(v_f8_max_b(a0, zf8), 0);                  \
            float256 f1 = convert_minifloat256_to_float256(v_f8_max_b(b0v, zf8), 0);                 \
            f0 = v_f8_add_b(f0, v_f8_max_b(a1, zf8)); f1 = v_f8_add_b(f1, v_f8_max_b(b1v, zf8));     \
            f0 = v_f8_add_b(f0, v_f8_max_b(a2, zf8)); f1 = v_f8_add_b(f1, v_f8_max_b(b2v, zf8));     \
            f0 = v_f8_add_b(f0, v_f8_max_b(a3, zf8)); f1 = v_f8_add_b(f1, v_f8_max_b(b3v, zf8));     \
            f0 = v_f8_add_b(f0, neg_tau);             f1 = v_f8_add_b(f1, neg_tau);                  \
            V5QS_SQZ_QUAD2_OK(p0, p1, (SQZ_P));                                                      \
            mf0 = convert_float256_to_minifloat256(f0, SW_CLIP_FP | SW_RU);                          \
            mf1 = convert_float256_to_minifloat256(f1, SW_CLIP_FP | SW_RU);                          \
            p0 = *((const char256*)&mf0);                                                            \
            p1 = *((const char256*)&mf1);                                                            \
        }                                                                                            \
        V5QS_SQZ_QUAD2_OK(p0, p1, (SQZ_P));                                                          \
    }                                                                                                \
} while (0)

void main(tensor dots_f8, tensor s_surv_qid, tensor s_surv_qsc, tensor s_meta, int b0, int seg_idx) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int W     = get_dim_size(dots_f8, 0);
    const int S_cap = get_dim_size(s_surv_qid, 0);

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
    const int64    qid_0   = lane_i + (b0 >> 2);

    int r_cur = start[1];
    int slot0_c = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r_cur, 0, 0, 0}, s_meta));
    int ntau_c  = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r_cur, 0, 0, 0}, s_meta));
    int n_vis_c = s_i32_ld_g((__global__ int*)gen_addr((int5){2, r_cur, 0, 0, 0}, s_meta));

    int sqz_id = 0;

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const int slot0 = slot0_c;
        const int ntau  = ntau_c;
        const int n_vis = n_vis_c;

        const int rn = r + 1;
        if (rn < end[1]) {
            slot0_c = s_i32_ld_g((__global__ int*)gen_addr((int5){0, rn, 0, 0, 0}, s_meta));
            ntau_c  = s_i32_ld_g((__global__ int*)gen_addr((int5){1, rn, 0, 0, 0}, s_meta));
            n_vis_c = s_i32_ld_g((__global__ int*)gen_addr((int5){2, rn, 0, 0, 0}, s_meta));
        }

        const int rem_cap = S_cap - slot0;
        const int skip = (slot0 < 0) | (rem_cap < 128) | (b0 >= n_vis);
        if (skip) {
            if (slot0 >= 0) v_i32_st_tnsr_partial((int5){4 + seg_idx, r, 0, 0, 0}, s_meta, z32, 0, 0);
            continue;
        }

        int n_tile_vis = n_vis - b0;
        if (n_tile_vis > W) n_tile_vis = W;
        const int full_512 = n_tile_vis >> 9;
        int rem_blk = n_tile_vis & 511;
        int c_rem   = full_512 << 9;

        const char256 ntc = (char256)(char)ntau;
        const minifloat256 neg_tau = *((const minifloat256*)&ntc);
        const int p = sqz_id++ & 3;
        const int5 dst_r = (int5){slot0, r, 0, 0, 0};
        V5QS_SQZ_RESET2(p);

        int64 surv  = z32;
        int64 qid_a = qid_0;
        int64 qid_b = qid_0 + 64;
        const int64 rem_v = (int64)rem_cap;

        if (full_512 > 0) {
            if (p == 0)      { V5QS_SCAN_ALL(0); }
            else if (p == 1) { V5QS_SCAN_ALL(1); }
            else if (p == 2) { V5QS_SCAN_ALL(2); }
            else             { V5QS_SCAN_ALL(3); }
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
                const minifloat256 mf = convert_float256_to_minifloat256(ac, SW_CLIP_FP | SW_RU);
                const char256 wa_r = v_i8_max_b(*((const char256*)&mf), (char)0);
                const char256 wa = (take < 256)
                    ? v_i8_mov_vb(wa_r, 0, z8, v_u8_cmp_less_b(lane_u8, (unsigned char)take), 0)
                    : wa_r;
                const int64 qsca = *((const int64*)&wa);
                int64 sv = surv;
                V5QS_SUM_BCAST1(sv, sh4, sh2, sh1);
                const int64 ok32 = v_i32_sel_leq_i32_b(sv + (int64)64, rem_v, m1_32, z32);
                const int64 pa   = v_i32_sel_neq_i32_b(qsca, 0, ok32, z32);
                const bool256 ba = v_i8_cmp_neq_b(*((const char256*)&pa), (char)0);
                surv -= pa;
                V5QS_SQZ_PAIR2(p, dst_r, s_surv_qid, s_surv_qsc, qid_lin, qsca, ba);
                qid_lin += 64;
                c_rem += 256;
                rem_blk -= take;
            }
        }

        V5QS_SQZ_FLUSH2(p, dst_r, s_surv_qid, s_surv_qsc);
        V5QS_SUM_BCAST1(surv, sh4, sh2, sh1);
        const int64 seg_end    = v_i32_min_b((int64)slot0 + surv, (int64)S_cap);
        const int64 next_slot0 = v_i32_min_b((seg_end + 63) & ~63, (int64)S_cap);
        const int64 seg_pk     = ((int64)slot0 << 16) | seg_end;
        v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, s_meta, next_slot0, 0, 0);
        v_i32_st_tnsr_partial((int5){4 + seg_idx, r, 0, 0, 0}, s_meta, seg_pk, 0, 0);
    }
}
