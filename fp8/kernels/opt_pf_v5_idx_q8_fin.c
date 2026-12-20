// SPDX-License-Identifier: Apache-2.0
// Prefill v5.5 Direct-SCAL Gaudi2 TPC-C Kernel:
//   500K Exact 4-Head Full-Scan Shifted-Origin Quad-F8 Indexer — Pure-Streaming Pass 0 +
//   6-Bit `uchar256` Binary Search + 4-Rotating-Counter (`0..3`) 2-Way Interleaved Quad Emitter
//   (`opt_pf_v5_idx_q8_fin.o`).
//
// Tensors (4, dim 0 fastest):
//   0 s_surv_qid I32 [S_cap, Bq]  survivor quad IDs (`blk_id >> 2`)
//   1 s_surv_qsc I32 [S_cap, Bq]  packed quad delta-scores `(d3<<24)|(d2<<16)|(d1<<8)|d0` (F8_143 in 0x01..0x7E; 0=dead)
//   2 s_meta     I32 [64, Bq]     SRAM per-row state: [0]=slot0 (-1=done), [1]=neg_tau, [2]=n_vis, [3]=n_seg, [4+k]=(st<<16)|en
//   3 blk_ids    I32 [512, Bq]    Output Top-512 block IDs
// SRFs (2):
//   S0 int flags     (0 = emit blk_ids)
//   S1 int n_seg_arg (> 0 => fixed segment count written by init + scans; <= 0 => read s_meta[3])
// Grid: dim 1 = row r in [0 .. Bq) -> add_tpc(..., Bq, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

#define V5QF_MAX_VEC 224  // up to 14,336 quads = 57,344 blocks (56 KiB VLM <= 80 KiB, < 255 so u8 counters NEVER overflow!)
#define V5QF_K_BLK   512

__local__ uchar256 v5qf_sc[V5QF_MAX_VEC];
__local__ int      v5qf_seg_st[32];
__local__ int      v5qf_seg_nv[32];

#define V5QF_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                       \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                      \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                        \
} while (0)

#define V5QF_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                      \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                       \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define V5QF_SHUF_U16(X, MAP)                                                                        \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define V5QF_PREFIX128(C_IN, EXC_OUT, TOT_OUT) do {                                                  \
    ushort128 ps__ = (C_IN);                                                                         \
    ps__ = v_u16_add_vb(ps__, V5QF_SHUF_U16(ps__, sr2),  0, ps__, ge1, 0);                           \
    ps__ = v_u16_add_vb(ps__, V5QF_SHUF_U16(ps__, sr4),  0, ps__, ge2, 0);                           \
    ps__ = v_u16_add_vb(ps__, V5QF_SHUF_U16(ps__, sr8),  0, ps__, ge4, 0);                           \
    ps__ = v_u16_add_vb(ps__, V5QF_SHUF_U16(ps__, sr16), 0, ps__, ge8, 0);                           \
    const ushort128 gtot__ = V5QF_SHUF_U16(ps__, sh_b15);                                            \
    const ushort128 gsw__  = v_u16_mov_group_b(gtot__, DM_ALL_MASK, DM_SWAP_GRP, 0);                 \
    ps__ = v_u16_add_vb(ps__, gsw__, 0, ps__, is_g0, 1);                                             \
    ushort128 dgt__ = gtot__ + gsw__;                                                                \
    dgt__ += V5QF_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                 \
    dgt__ += V5QF_DG_U16(dgt__, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                 \
    ps__  += V5QF_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                 \
    (EXC_OUT) = ps__ - (C_IN);                                                                       \
    (TOT_OUT) = V5QF_DG_U16(dgt__, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                              \
} while (0)

#define V5QF_BKT3_ACC(U, B1, B2, B3) do {                                                            \
    (B1) = v_u8_add_vb((B1), (unsigned char)1u, 0, (B1), v_u8_cmp_geq_b((U), (unsigned char)0x20u), 0); \
    (B2) = v_u8_add_vb((B2), (unsigned char)1u, 0, (B2), v_u8_cmp_geq_b((U), (unsigned char)0x40u), 0); \
    (B3) = v_u8_add_vb((B3), (unsigned char)1u, 0, (B3), v_u8_cmp_geq_b((U), (unsigned char)0x60u), 0); \
} while (0)

#define V5QF_SUM_BCAST3(V0, V1, V2, SH4, SH2, SH1) do {                                              \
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

#define V5QF_EMIT_ONE(SID_C, QID, U0) do {                                                           \
    const bool256 igt__ = v_u8_cmp_grt_b((U0), th8);                                                 \
    const bool256 ieq__ = v_u8_cmp_eq_b((U0), th8);                                                  \
    const bool256 tk__  = v_u8_cmp_less_vb(seen8, quota8, 0, igt__, ieq__, 0);                       \
    seen8 = v_u8_add_vb(seen8, (unsigned char)1u, 0, seen8, ieq__, 0);                               \
    const char256 m8__  = v_i8_mov_vb((char256)-1, 0, z8, tk__, 0);                                  \
    const int256  m32__ = convert_char256_to_int256(m8__, 0);                                        \
    const int64   b0__  = (QID) << 2;                                                                \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), b0__,     0, v_i8_cmp_neq_b(*((const char256*)&m32__.v1), z8), 0); \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), b0__ | 1, 0, v_i8_cmp_neq_b(*((const char256*)&m32__.v2), z8), 0); \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), b0__ | 2, 0, v_i8_cmp_neq_b(*((const char256*)&m32__.v3), z8), 0); \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), b0__ | 3, 0, v_i8_cmp_neq_b(*((const char256*)&m32__.v4), z8), 0); \
} while (0)

#define V5QF_EMIT_PAIR(SID_C, Q0, Q1, U0, U1) do {                                                   \
    const bool256 igt0__ = v_u8_cmp_grt_b((U0), th8);                                                \
    const bool256 ieq0__ = v_u8_cmp_eq_b((U0), th8);                                                 \
    const bool256 igt1__ = v_u8_cmp_grt_b((U1), th8);                                                \
    const bool256 ieq1__ = v_u8_cmp_eq_b((U1), th8);                                                 \
    const bool256 tk0__  = v_u8_cmp_less_vb(seen8, quota8, 0, igt0__, ieq0__, 0);                    \
    seen8 = v_u8_add_vb(seen8, (unsigned char)1u, 0, seen8, ieq0__, 0);                              \
    const char256 m8_0__ = v_i8_mov_vb((char256)-1, 0, z8, tk0__, 0);                                \
    const bool256 tk1__  = v_u8_cmp_less_vb(seen8, quota8, 0, igt1__, ieq1__, 0);                    \
    seen8 = v_u8_add_vb(seen8, (unsigned char)1u, 0, seen8, ieq1__, 0);                              \
    const char256 m8_1__ = v_i8_mov_vb((char256)-1, 0, z8, tk1__, 0);                                \
    const int256  m32_0__ = convert_char256_to_int256(m8_0__, 0);                                    \
    const int256  m32_1__ = convert_char256_to_int256(m8_1__, 0);                                    \
    const int64   b0__  = (Q0) << 2, b1__ = (Q1) << 2;                                               \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), b0__,     0, v_i8_cmp_neq_b(*((const char256*)&m32_0__.v1), z8), 0); \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), b0__ | 1, 0, v_i8_cmp_neq_b(*((const char256*)&m32_0__.v2), z8), 0); \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), b0__ | 2, 0, v_i8_cmp_neq_b(*((const char256*)&m32_0__.v3), z8), 0); \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), b0__ | 3, 0, v_i8_cmp_neq_b(*((const char256*)&m32_0__.v4), z8), 0); \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), b1__,     0, v_i8_cmp_neq_b(*((const char256*)&m32_1__.v1), z8), 0); \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), b1__ | 1, 0, v_i8_cmp_neq_b(*((const char256*)&m32_1__.v2), z8), 0); \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), b1__ | 2, 0, v_i8_cmp_neq_b(*((const char256*)&m32_1__.v3), z8), 0); \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), b1__ | 3, 0, v_i8_cmp_neq_b(*((const char256*)&m32_1__.v4), z8), 0); \
} while (0)

// Compact 2-Way Interleaved 4-Rotating-Counter Quad Emitter (hides all VPU latency & fits 4 counters < 32 KiB!)
#define V5QF_EMIT_ALL(SID_C) do {                                                                    \
    reset_sqz_cntr((SID_C), 0);                                                                      \
    int vi = 0;                                                                                      \
    _Pragma("clang loop unroll(disable)")                                                            \
    for (int asg = 0; asg < n_act_seg; ++asg) {                                                      \
        int5 cp = (int5){v5qf_seg_st[asg], r, 0, 0, 0};                                              \
        const int nv = v5qf_seg_nv[asg];                                                             \
        const int np = nv >> 1;                                                                      \
        if (np > 0) {                                                                                \
            int64 q0 = v_i32_ld_tnsr_b(cp, s_surv_qid); cp[0] += 64;                                 \
            int64 q1 = v_i32_ld_tnsr_b(cp, s_surv_qid); cp[0] += 64;                                 \
            const int n_pip = np - 1;                                                                \
            _Pragma("clang loop unroll(disable)")                                                    \
            for (int k = 0; k < n_pip; ++k) {                                                        \
                const int64 a0 = q0, a1 = q1;                                                        \
                q0 = v_i32_ld_tnsr_b(cp, s_surv_qid); cp[0] += 64;                                   \
                q1 = v_i32_ld_tnsr_b(cp, s_surv_qid); cp[0] += 64;                                   \
                const uchar256 u0 = v5qf_sc[vi + 0], u1 = v5qf_sc[vi + 1]; vi += 2;                  \
                V5QF_EMIT_PAIR((SID_C), a0, a1, u0, u1);                                             \
            }                                                                                        \
            { const uchar256 u0 = v5qf_sc[vi + 0], u1 = v5qf_sc[vi + 1]; vi += 2; V5QF_EMIT_PAIR((SID_C), q0, q1, u0, u1); } \
        }                                                                                            \
        if (nv & 1) {                                                                                \
            const int64 qc = v_i32_ld_tnsr_b(cp, s_surv_qid);                                        \
            const uchar256 u0 = v5qf_sc[vi++];                                                       \
            V5QF_EMIT_ONE((SID_C), qc, u0);                                                          \
        }                                                                                            \
    }                                                                                                \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), (int64)0, SW_FLUSH, (bool256)0, 0);                   \
} while (0)

void main(tensor s_surv_qid, tensor s_surv_qsc, tensor s_meta, tensor blk_ids, int flags, int n_seg_arg) {
    cache_invalidate(SW_D);
    (void)flags;

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int64 lane_i   = (int64)V_LANE_ID_32;
    const uint64 lanes_u = (uint64)lane_i;
    const uint64 l8_u    = lanes_u & 7u;
    const uint64 sh4_u   = ((l8_u ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 sh2_u   = ((l8_u ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 sh1_u   = ((l8_u ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4   = *((const uchar256*)&sh4_u);
    const uchar256 sh2   = *((const uchar256*)&sh2_u);
    const uchar256 sh1   = *((const uchar256*)&sh1_u);

    // Proven 128-lane exclusive prefix sum shuffle maps & predicates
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

    const ushort128 z16     = (ushort128)0u;
    const ushort128 c255_16 = (ushort128)255u;
    const int64     z32     = (int64)0;
    const char256   z8      = (char256)0;
    const uchar256  zu8     = (uchar256)0u;
    const int64     target_v = (int64)V5QF_K_BLK;
    int sqz_id = 0;

    int r_init = start[1];
    int slot0_c = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r_init, 0, 0, 0}, s_meta));
    int n_seg_c = (n_seg_arg > 0) ? n_seg_arg : s_i32_ld_g((__global__ int*)gen_addr((int5){3, r_init, 0, 0, 0}, s_meta));

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const int slot0 = slot0_c;
        const int n_seg = n_seg_c;
        const int rn = r + 1;
        if (rn < end[1]) {
            slot0_c = s_i32_ld_g((__global__ int*)gen_addr((int5){0, rn, 0, 0, 0}, s_meta));
            if (n_seg_arg <= 0) n_seg_c = s_i32_ld_g((__global__ int*)gen_addr((int5){3, rn, 0, 0, 0}, s_meta));
        }
        if ((slot0 <= 0) | (n_seg <= 0)) continue;

        // Pass 0: Pure 4-Deep SW-Pipelined Streaming (`s_surv_qsc` -> `v5qf_sc`) + FREE VPU BKT3 (resolves bits 6 & 5!)
        int n_vec = 0;
        int n_act_seg = 0;
        uchar256 b1 = zu8, b2 = zu8, b3 = zu8;
        int pk_c = s_i32_ld_g((__global__ int*)gen_addr((int5){4, r, 0, 0, 0}, s_meta));
        #pragma clang loop unroll(disable)
        for (int sg = 0; sg < n_seg; ++sg) {
            const int pk = pk_c;
            if (sg + 1 < n_seg) {
                pk_c = s_i32_ld_g((__global__ int*)gen_addr((int5){5 + sg, r, 0, 0, 0}, s_meta));
            }
            const int seg_start = (pk >> 16) & 0xffff;
            const int seg_end   = pk & 0xffff;
            if (seg_start >= seg_end || n_vec >= V5QF_MAX_VEC) continue;
            const int seg_nvec = (seg_end - seg_start + 63) >> 6;
            const int take_v = (n_vec + seg_nvec <= V5QF_MAX_VEC) ? seg_nvec : (V5QF_MAX_VEC - n_vec);
            v5qf_seg_st[n_act_seg] = seg_start;
            v5qf_seg_nv[n_act_seg] = take_v;
            ++n_act_seg;

            int5 cp = (int5){seg_start, r, 0, 0, 0};
            const int full_4 = (take_v >= 4) ? ((take_v - 4) >> 2) : 0;
            if (take_v >= 4) {
                int64 q0 = v_i32_ld_tnsr_b(cp, s_surv_qsc); cp[0] += 64;
                int64 q1 = v_i32_ld_tnsr_b(cp, s_surv_qsc); cp[0] += 64;
                int64 q2 = v_i32_ld_tnsr_b(cp, s_surv_qsc); cp[0] += 64;
                int64 q3 = v_i32_ld_tnsr_b(cp, s_surv_qsc); cp[0] += 64;
                #pragma clang loop unroll(disable)
                for (int k = 0; k < full_4; ++k) {
                    const uchar256 u0 = *((const uchar256*)&q0); v5qf_sc[n_vec + 0] = u0; q0 = v_i32_ld_tnsr_b(cp, s_surv_qsc); cp[0] += 64; V5QF_BKT3_ACC(u0, b1, b2, b3);
                    const uchar256 u1 = *((const uchar256*)&q1); v5qf_sc[n_vec + 1] = u1; q1 = v_i32_ld_tnsr_b(cp, s_surv_qsc); cp[0] += 64; V5QF_BKT3_ACC(u1, b1, b2, b3);
                    const uchar256 u2 = *((const uchar256*)&q2); v5qf_sc[n_vec + 2] = u2; q2 = v_i32_ld_tnsr_b(cp, s_surv_qsc); cp[0] += 64; V5QF_BKT3_ACC(u2, b1, b2, b3);
                    const uchar256 u3 = *((const uchar256*)&q3); v5qf_sc[n_vec + 3] = u3; q3 = v_i32_ld_tnsr_b(cp, s_surv_qsc); cp[0] += 64; V5QF_BKT3_ACC(u3, b1, b2, b3);
                    n_vec += 4;
                }
                const int rem_p = take_v - 4 - (full_4 << 2);  // 0..3
                #pragma clang loop unroll(disable)
                for (int k = 0; k < rem_p; ++k) {
                    const int64 sq = q0; q0 = q1; q1 = q2; q2 = q3;
                    q3 = v_i32_ld_tnsr_b(cp, s_surv_qsc); cp[0] += 64;
                    const uchar256 us = *((const uchar256*)&sq);
                    v5qf_sc[n_vec++] = us; V5QF_BKT3_ACC(us, b1, b2, b3);
                }
                const uchar256 u0 = *((const uchar256*)&q0); v5qf_sc[n_vec++] = u0; V5QF_BKT3_ACC(u0, b1, b2, b3);
                const uchar256 u1 = *((const uchar256*)&q1); v5qf_sc[n_vec++] = u1; V5QF_BKT3_ACC(u1, b1, b2, b3);
                const uchar256 u2 = *((const uchar256*)&q2); v5qf_sc[n_vec++] = u2; V5QF_BKT3_ACC(u2, b1, b2, b3);
                const int last_pos = seg_start + ((take_v - 1) << 6);
                const int64 qsc_last = v_i32_mov_vb(q3, 0, z32, v_i32_cmp_less_b(lane_i + last_pos, seg_end), 0);
                const uchar256 u3 = *((const uchar256*)&qsc_last); v5qf_sc[n_vec++] = u3; V5QF_BKT3_ACC(u3, b1, b2, b3);
            } else {
                #pragma clang loop unroll(disable)
                for (int k = 0; k < take_v; ++k) {
                    int64 sq = v_i32_ld_tnsr_b(cp, s_surv_qsc); cp[0] += 64;
                    if (k == take_v - 1) {
                        const int last_pos = seg_start + (k << 6);
                        sq = v_i32_mov_vb(sq, 0, z32, v_i32_cmp_less_b(lane_i + last_pos, seg_end), 0);
                    }
                    const uchar256 us = *((const uchar256*)&sq);
                    v5qf_sc[n_vec++] = us; V5QF_BKT3_ACC(us, b1, b2, b3);
                }
            }
        }
        if (n_vec <= 0) continue;

        // Resolve bits 6 & 5 from FREE Pass-0 BKT3 -> only 5 binary-search passes (`bit = 4..0`, -29% Pass 1!)
        const int256 w1 = convert_uchar256_to_int256(b1, 0);
        const int256 w2 = convert_uchar256_to_int256(b2, 0);
        const int256 w3 = convert_uchar256_to_int256(b3, 0);
        int64 c1_tot = (w1.v1 + w1.v2) + (w1.v3 + w1.v4);
        int64 c2_tot = (w2.v1 + w2.v2) + (w2.v3 + w2.v4);
        int64 c3_tot = (w3.v1 + w3.v2) + (w3.v3 + w3.v4);
        V5QF_SUM_BCAST3(c1_tot, c2_tot, c3_tot, sh4, sh2, sh1);
        const bool64 ge1_b = v_i32_cmp_geq_b(c1_tot, target_v);
        const bool64 ge2_b = v_i32_cmp_geq_b(c2_tot, target_v);
        const bool64 ge3_b = v_i32_cmp_geq_b(c3_tot, target_v);
        uint64 th_u  = v_u32_mov_vb((uint64)0x20u, 0, (uint64)0u, ge1_b, 0);
        int64 hi_cnt = v_i32_mov_vb(c2_tot,        0, c1_tot,     ge1_b, 0);
        th_u         = v_u32_mov_vb((uint64)0x40u, 0, th_u,       ge2_b, 0);
        hi_cnt       = v_i32_mov_vb(c3_tot,        0, hi_cnt,     ge2_b, 0);
        th_u         = v_u32_mov_vb((uint64)0x60u, 0, th_u,       ge3_b, 0);
        hi_cnt       = v_i32_mov_vb(z32,           0, hi_cnt,     ge3_b, 0);

        // Pass 1: 5-Bit 4-Way SW-Pipelined `uchar256` Binary Search (`bit = 4..0`, 256 blocks/cycle!)
        #pragma clang loop unroll(disable)
        for (int bit = 4; bit >= 0; --bit) {
            const uint64 mid_32  = th_u | ((uint64)1u << bit);
            const uint64 mid_rep = mid_32 * (uint64)0x01010101u;
            const uchar256 mid8  = *((const uchar256*)&mid_rep);

            uchar256 c0 = zu8, c1 = zu8, c2 = zu8, c3 = zu8;
            int v = 0;
            if (n_vec >= 8) {
                uchar256 k0 = v5qf_sc[0], k1 = v5qf_sc[1], k2 = v5qf_sc[2], k3 = v5qf_sc[3];
                #pragma clang loop unroll(disable)
                for (v = 4; v + 3 < n_vec; v += 4) {
                    const bool256 m0 = v_u8_cmp_geq_b(k0, mid8); k0 = v5qf_sc[v + 0];
                    const bool256 m1 = v_u8_cmp_geq_b(k1, mid8); k1 = v5qf_sc[v + 1];
                    const bool256 m2 = v_u8_cmp_geq_b(k2, mid8); k2 = v5qf_sc[v + 2];
                    const bool256 m3 = v_u8_cmp_geq_b(k3, mid8); k3 = v5qf_sc[v + 3];
                    c0 = v_u8_add_vb(c0, (unsigned char)1u, 0, c0, m0, 0);
                    c1 = v_u8_add_vb(c1, (unsigned char)1u, 0, c1, m1, 0);
                    c2 = v_u8_add_vb(c2, (unsigned char)1u, 0, c2, m2, 0);
                    c3 = v_u8_add_vb(c3, (unsigned char)1u, 0, c3, m3, 0);
                }
                c0 = v_u8_add_vb(c0, (unsigned char)1u, 0, c0, v_u8_cmp_geq_b(k0, mid8), 0);
                c1 = v_u8_add_vb(c1, (unsigned char)1u, 0, c1, v_u8_cmp_geq_b(k1, mid8), 0);
                c2 = v_u8_add_vb(c2, (unsigned char)1u, 0, c2, v_u8_cmp_geq_b(k2, mid8), 0);
                c3 = v_u8_add_vb(c3, (unsigned char)1u, 0, c3, v_u8_cmp_geq_b(k3, mid8), 0);
            }
            #pragma clang loop unroll(disable)
            for (; v < n_vec; ++v) {
                c0 = v_u8_add_vb(c0, (unsigned char)1u, 0, c0, v_u8_cmp_geq_b(v5qf_sc[v], mid8), 0);
            }
            const int256 rw = convert_uchar256_to_int256((c0 + c1) + (c2 + c3), 0);
            int64 cnt = (rw.v1 + rw.v2) + (rw.v3 + rw.v4);
            V5QF_SUM_BCAST1(cnt, sh4, sh2, sh1);

            const bool64 ge = v_i32_cmp_geq_b(cnt, target_v);
            th_u   = v_u32_mov_vb(mid_32, 0, th_u, ge, 0);
            hi_cnt = v_i32_mov_vb(cnt,    0, hi_cnt, ge, 1);
        }

        th_u = v_u32_max_b(th_u, (uint64)1u);
        const uint64 th_rep = th_u * (uint64)0x01010101u;
        const uchar256 th8  = *((const uchar256*)&th_rep);

        // Pass 2A: 4-Way SW-Pipelined Exact 256-Lane Equal-Tie Prefix Quota (SW_LINEAR 2x128)
        const uint64 rem_eq_u = (uint64)v_i32_max_b(target_v - hi_cnt, z32);
        const uint64 rem_eq_d = rem_eq_u | (rem_eq_u << 16);
        const ushort128 rem_eq_v = *((const ushort128*)&rem_eq_d);
        uchar256 eq0 = zu8, eq1 = zu8, eq2 = zu8, eq3 = zu8;
        int veq = 0;
        if (n_vec >= 8) {
            uchar256 e0 = v5qf_sc[0], e1 = v5qf_sc[1], e2 = v5qf_sc[2], e3 = v5qf_sc[3];
            #pragma clang loop unroll(disable)
            for (veq = 4; veq + 3 < n_vec; veq += 4) {
                eq0 = v_u8_add_vb(eq0, (unsigned char)1u, 0, eq0, v_u8_cmp_eq_b(e0, th8), 0); e0 = v5qf_sc[veq + 0];
                eq1 = v_u8_add_vb(eq1, (unsigned char)1u, 0, eq1, v_u8_cmp_eq_b(e1, th8), 0); e1 = v5qf_sc[veq + 1];
                eq2 = v_u8_add_vb(eq2, (unsigned char)1u, 0, eq2, v_u8_cmp_eq_b(e2, th8), 0); e2 = v5qf_sc[veq + 2];
                eq3 = v_u8_add_vb(eq3, (unsigned char)1u, 0, eq3, v_u8_cmp_eq_b(e3, th8), 0); e3 = v5qf_sc[veq + 3];
            }
            eq0 = v_u8_add_vb(eq0, (unsigned char)1u, 0, eq0, v_u8_cmp_eq_b(e0, th8), 0);
            eq1 = v_u8_add_vb(eq1, (unsigned char)1u, 0, eq1, v_u8_cmp_eq_b(e1, th8), 0);
            eq2 = v_u8_add_vb(eq2, (unsigned char)1u, 0, eq2, v_u8_cmp_eq_b(e2, th8), 0);
            eq3 = v_u8_add_vb(eq3, (unsigned char)1u, 0, eq3, v_u8_cmp_eq_b(e3, th8), 0);
        }
        #pragma clang loop unroll(disable)
        for (; veq < n_vec; ++veq) {
            eq0 = v_u8_add_vb(eq0, (unsigned char)1u, 0, eq0, v_u8_cmp_eq_b(v5qf_sc[veq], th8), 0);
        }
        const uchar256 eq_v = (eq0 + eq1) + (eq2 + eq3);
        const ushort256 eq16 = convert_uchar256_to_ushort256(eq_v, SW_LINEAR);
        ushort128 ps_lo, tot_lo, ps_hi, tot_hi;
        V5QF_PREFIX128(eq16.v1, ps_lo, tot_lo);
        V5QF_PREFIX128(eq16.v2, ps_hi, tot_hi);
        ps_hi += tot_lo;
        const ushort128 q_lo = v_u16_min_b(v_u16_sel_grt_u16_b(rem_eq_v, ps_lo, rem_eq_v - ps_lo, z16), c255_16);
        const ushort128 q_hi = v_u16_min_b(v_u16_sel_grt_u16_b(rem_eq_v, ps_hi, rem_eq_v - ps_hi, z16), c255_16);
        const uchar256 quota8 = convert_ushort256_to_uchar256((ushort256){q_lo, q_hi}, SW_LINEAR);
        uchar256 seen8 = zu8;

        // Pass 2B: 4-Rotating-Counter (`0..3`) 2-Way Interleaved Quad Emitter -> blk_ids[512, Bq]!
        const int sid = sqz_id++ & 3;
        const int5 dst_r = (int5){0, r, 0, 0, 0};
        if (sid == 0)      { V5QF_EMIT_ALL(0); }
        else if (sid == 1) { V5QF_EMIT_ALL(1); }
        else if (sid == 2) { V5QF_EMIT_ALL(2); }
        else               { V5QF_EMIT_ALL(3); }
    }
}
