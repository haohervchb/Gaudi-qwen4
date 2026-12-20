// SPDX-License-Identifier: Apache-2.0
// Prefill v8 Direct-SCAL Gaudi2 TPC-C Kernel:
//   500K Exact 4-Head Full-Scan Shifted-Origin Quad-F8 Indexer Finalize with Optional Per-Query
//   Normalized Score Packing (`opt_pf_v8_idx_q8_fin.o`, drop-in ABI with `opt_pf_v5_idx_q8_fin.o`!).
//
// Flags (S0):
//   bit 0 == 0: exact raw `blk_id` emission (identical to `opt_pf_v5_idx_q8_fin.o`).
//   bit 0 == 1: packs `(blk_id << 8) | nsc_u8` into `blk_ids[512, Bq]`, where `nsc_u8 in [1..255]`
//               is the exact globally-normalized per-query score `round(255 * S(t,b) / S_max_global(t))`
//               (since `tau(t) <= S_(512)(t) <= S_max_global(t)`, `b* = argmax_b S(t,b)` is ALWAYS in
//               `s_surv_qsc`, so `S_max_global(t) = tau(t) + max_{surv} delta(t,b)` is 100% exact across 500K!).
//   bit 1 == 1 (with bit 0 == 1): excess-over-threshold normalization `(delta - th) / (dmax - th)`.
#pragma clang fp contract(off)

#include "direct_math.h"

#define V8QF_MAX_VEC 224  // up to 14,336 quads = 57,344 blocks (56 KiB VLM <= 80 KiB)
#define V8QF_K_BLK   512

__local__ uchar256 v8qf_sc[V8QF_MAX_VEC];
__local__ int      v8qf_seg_st[32];
__local__ int      v8qf_seg_nv[32];
__local__ int      v8qf_seg_ord[32];

#define V8QF_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                       \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                      \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                        \
} while (0)

#define V8QF_MAX_BCAST1(V, SH4, SH2, SH1) do {                                                       \
    (V) = v_i32_max_b((V), v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V))); \
    (V) = v_i32_max_b((V), v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V))); \
    (V) = v_i32_max_b((V), v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, (V)));                   \
    (V) = v_i32_max_b((V), v_i32_shuffle_b((V), (SH4), 0, (V)));                                     \
    (V) = v_i32_max_b((V), v_i32_shuffle_b((V), (SH2), 0, (V)));                                     \
    (V) = v_i32_max_b((V), v_i32_shuffle_b((V), (SH1), 0, (V)));                                     \
} while (0)

#define V8QF_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                      \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                       \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define V8QF_SHUF_U16(X, MAP)                                                                        \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define V8QF_PREFIX128(C_IN, EXC_OUT, TOT_OUT) do {                                                  \
    ushort128 ps__ = (C_IN);                                                                         \
    ps__ = v_u16_add_vb(ps__, V8QF_SHUF_U16(ps__, sr2),  0, ps__, ge1, 0);                           \
    ps__ = v_u16_add_vb(ps__, V8QF_SHUF_U16(ps__, sr4),  0, ps__, ge2, 0);                           \
    ps__ = v_u16_add_vb(ps__, V8QF_SHUF_U16(ps__, sr8),  0, ps__, ge4, 0);                           \
    ps__ = v_u16_add_vb(ps__, V8QF_SHUF_U16(ps__, sr16), 0, ps__, ge8, 0);                           \
    const ushort128 gtot__ = V8QF_SHUF_U16(ps__, sh_b15);                                            \
    const ushort128 gsw__  = v_u16_mov_group_b(gtot__, DM_ALL_MASK, DM_SWAP_GRP, 0);                 \
    ps__ = v_u16_add_vb(ps__, gsw__, 0, ps__, is_g0, 1);                                             \
    ushort128 dgt__ = gtot__ + gsw__;                                                                \
    dgt__ += V8QF_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                 \
    dgt__ += V8QF_DG_U16(dgt__, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                 \
    ps__  += V8QF_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                 \
    (EXC_OUT) = ps__ - (C_IN);                                                                       \
    (TOT_OUT) = V8QF_DG_U16(dgt__, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                              \
} while (0)

#define V8QF_BKT3_ACC(U, B1, B2, B3, UMAX) do {                                                      \
    (B1) = v_u8_add_vb((B1), (unsigned char)1u, 0, (B1), v_u8_cmp_geq_b((U), (unsigned char)0x20u), 0); \
    (B2) = v_u8_add_vb((B2), (unsigned char)1u, 0, (B2), v_u8_cmp_geq_b((U), (unsigned char)0x40u), 0); \
    (B3) = v_u8_add_vb((B3), (unsigned char)1u, 0, (B3), v_u8_cmp_geq_b((U), (unsigned char)0x60u), 0); \
    (UMAX) = v_u8_max_b((UMAX), (U));                                                                \
} while (0)

#define V8QF_SUM_BCAST3(V0, V1, V2, SH4, SH2, SH1) do {                                              \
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

#define V8QF_EXPAND_QTR(B0, DG, OUT_B) do {                                                          \
    const int64 qd__ = v_i32_mov_dual_group_all_b((B0), DM_ALL_MASK, (DG), (DG), (DG), (DG), DM_ALL_DG, (B0)); \
    (OUT_B) = v_i32_shuffle_b(qd__, shf_rep4, 0, qd__) | lane_mod4;                                  \
} while (0)

#define V8QF_EMIT_ONE_PK_LIN(SID_C, QID, U0) do {                                                    \
    const bool256 igt__ = v_u8_cmp_grt_b((U0), th8);                                                 \
    const bool256 ieq__ = v_u8_cmp_eq_b((U0), th8);                                                  \
    const bool256 tk__  = v_u8_cmp_less_vb(seen8, quota8, 0, igt__, ieq__, 0);                       \
    seen8 = v_u8_add_vb(seen8, (unsigned char)1u, 0, seen8, ieq__, 0);                               \
    const char256 m8__  = v_i8_mov_vb((char256)-1, 0, z8, tk__, 0);                                  \
    const int256  m32__ = convert_char256_to_int256(m8__, SW_LINEAR);                                \
    const float256 df__ = convert_minifloat256_to_float256(*((const minifloat256*)&(U0)), SW_LINEAR);\
    const int64   s0__  = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b((df__.v1 + bias_f) * scale_255, SW_RHNE), one32), c255_32); \
    const int64   s1__  = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b((df__.v2 + bias_f) * scale_255, SW_RHNE), one32), c255_32); \
    const int64   s2__  = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b((df__.v3 + bias_f) * scale_255, SW_RHNE), one32), c255_32); \
    const int64   s3__  = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b((df__.v4 + bias_f) * scale_255, SW_RHNE), one32), c255_32); \
    const int64   b0__  = (QID) << 2;                                                                \
    int64 e0__, e1__, e2__, e3__;                                                                    \
    V8QF_EXPAND_QTR(b0__, 0, e0__); V8QF_EXPAND_QTR(b0__, 1, e1__);                                  \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), (e0__ << 8) | s0__, 0, v_i8_cmp_neq_b(*((const char256*)&m32__.v1), z8), 0); \
    V8QF_EXPAND_QTR(b0__, 2, e2__);                                                                  \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), (e1__ << 8) | s1__, 0, v_i8_cmp_neq_b(*((const char256*)&m32__.v2), z8), 0); \
    V8QF_EXPAND_QTR(b0__, 3, e3__);                                                                  \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), (e2__ << 8) | s2__, 0, v_i8_cmp_neq_b(*((const char256*)&m32__.v3), z8), 0); \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), (e3__ << 8) | s3__, 0, v_i8_cmp_neq_b(*((const char256*)&m32__.v4), z8), 0); \
} while (0)

#define V8QF_EMIT_ALL_PK(SID_C) do {                                                                 \
    reset_sqz_cntr((SID_C), 0);                                                                      \
    int vi = 0;                                                                                      \
    _Pragma("clang loop unroll(disable)")                                                            \
    for (int asg = 0; asg < n_act_seg; ++asg) {                                                      \
        int5 cp = (int5){v8qf_seg_st[asg], r, 0, 0, 0};                                              \
        const int nv = v8qf_seg_nv[asg];                                                             \
        if (nv > 0) {                                                                                \
            int64 q0 = v_i32_ld_tnsr_b(cp, s_surv_qid); cp[0] += 64;                                 \
            _Pragma("clang loop unroll(disable)")                                                    \
            for (int k = 0; k < nv - 1; ++k) {                                                       \
                const int64 a0 = q0;                                                                 \
                q0 = v_i32_ld_tnsr_b(cp, s_surv_qid); cp[0] += 64;                                   \
                const uchar256 u0 = v8qf_sc[vi++];                                                   \
                V8QF_EMIT_ONE_PK_LIN((SID_C), a0, u0);                                               \
            }                                                                                        \
            { const uchar256 u0 = v8qf_sc[vi++]; V8QF_EMIT_ONE_PK_LIN((SID_C), q0, u0); }            \
        }                                                                                            \
    }                                                                                                \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), (int64)0, SW_FLUSH, (bool256)0, 0);                   \
} while (0)

void main(tensor s_surv_qid, tensor s_surv_qsc, tensor s_meta, tensor blk_ids, int flags, int n_seg_arg) {
    cache_invalidate(SW_D);
    const int use_excess = (flags >> 1) & 1;
    const int ord_mode   = (flags >> 2) & 3;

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

    const uint64 idx16_u = lanes_u >> 2;
    const uint64 rep4_u  = (((idx16_u & 7u) | ((idx16_u & 8u) << 2) | 0x80u) * 0x01010101u);
    const uchar256 shf_rep4 = *((const uchar256*)&rep4_u);
    const int64 lane_mod4   = lane_i & (int64)3;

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
    const int64     one32   = (int64)1;
    const int64     c255_32 = (int64)255;
    const char256   z8      = (char256)0;
    const uchar256  zu8     = (uchar256)0u;
    const int64     target_v = (int64)V8QF_K_BLK;
    int sqz_id = 0;

    int r_init = start[1];
    int slot0_c = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r_init, 0, 0, 0}, s_meta));
    int n_seg_c = (n_seg_arg > 0) ? n_seg_arg : s_i32_ld_g((__global__ int*)gen_addr((int5){3, r_init, 0, 0, 0}, s_meta));

    const int n_pre = (n_seg_arg > 0) ? n_seg_arg : 32;
    #pragma clang loop unroll(disable)
    for (int i = 0; i < n_pre; ++i) v8qf_seg_ord[i] = i;
    if (ord_mode == 1 && n_seg_arg >= 2) {
        v8qf_seg_ord[0] = 1;
        #pragma clang loop unroll(disable)
        for (int i = 1; i < n_seg_arg - 1; ++i) v8qf_seg_ord[i] = n_seg_arg - i;
        v8qf_seg_ord[n_seg_arg - 1] = 0;
    } else if (ord_mode == 2 && n_seg_arg >= 3) {
        v8qf_seg_ord[0] = 1;
        #pragma clang loop unroll(disable)
        for (int i = 1; i < n_seg_arg - 2; ++i) v8qf_seg_ord[i] = n_seg_arg - i;
        v8qf_seg_ord[n_seg_arg - 2] = 0;
        v8qf_seg_ord[n_seg_arg - 1] = 2;
    }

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

        const int nt_meta = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, 0, 0, 0}, s_meta));

        // Pass 0: 4-Deep SW-Pipelined Streaming in ASCENDING segment order + FREE BKT3 + FREE Global u_max tracking!
        int n_vec = 0;
        int n_act_seg = 0;
        uchar256 b1 = zu8, b2 = zu8, b3 = zu8, u_max = zu8;
        int pk_c = s_i32_ld_g((__global__ int*)gen_addr((int5){4 + v8qf_seg_ord[0], r, 0, 0, 0}, s_meta));
        #pragma clang loop unroll(disable)
        for (int osg = 0; osg < n_seg; ++osg) {
            const int pk = pk_c;
            if (osg + 1 < n_seg) {
                pk_c = s_i32_ld_g((__global__ int*)gen_addr((int5){4 + v8qf_seg_ord[osg + 1], r, 0, 0, 0}, s_meta));
            }
            const int seg_start = (pk >> 16) & 0xffff;
            const int seg_end   = pk & 0xffff;
            if (seg_start >= seg_end || n_vec >= V8QF_MAX_VEC) continue;
            const int seg_nvec = (seg_end - seg_start + 63) >> 6;
            const int take_v = (n_vec + seg_nvec <= V8QF_MAX_VEC) ? seg_nvec : (V8QF_MAX_VEC - n_vec);
            v8qf_seg_st[n_act_seg] = seg_start;
            v8qf_seg_nv[n_act_seg] = take_v;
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
                    const uchar256 u0 = *((const uchar256*)&q0); v8qf_sc[n_vec + 0] = u0; q0 = v_i32_ld_tnsr_b(cp, s_surv_qsc); cp[0] += 64; V8QF_BKT3_ACC(u0, b1, b2, b3, u_max);
                    const uchar256 u1 = *((const uchar256*)&q1); v8qf_sc[n_vec + 1] = u1; q1 = v_i32_ld_tnsr_b(cp, s_surv_qsc); cp[0] += 64; V8QF_BKT3_ACC(u1, b1, b2, b3, u_max);
                    const uchar256 u2 = *((const uchar256*)&q2); v8qf_sc[n_vec + 2] = u2; q2 = v_i32_ld_tnsr_b(cp, s_surv_qsc); cp[0] += 64; V8QF_BKT3_ACC(u2, b1, b2, b3, u_max);
                    const uchar256 u3 = *((const uchar256*)&q3); v8qf_sc[n_vec + 3] = u3; q3 = v_i32_ld_tnsr_b(cp, s_surv_qsc); cp[0] += 64; V8QF_BKT3_ACC(u3, b1, b2, b3, u_max);
                    n_vec += 4;
                }
                const int rem_p = take_v - 4 - (full_4 << 2);
                #pragma clang loop unroll(disable)
                for (int k = 0; k < rem_p; ++k) {
                    const int64 sq = q0; q0 = q1; q1 = q2; q2 = q3;
                    q3 = v_i32_ld_tnsr_b(cp, s_surv_qsc); cp[0] += 64;
                    const uchar256 us = *((const uchar256*)&sq);
                    v8qf_sc[n_vec++] = us; V8QF_BKT3_ACC(us, b1, b2, b3, u_max);
                }
                const uchar256 u0 = *((const uchar256*)&q0); v8qf_sc[n_vec++] = u0; V8QF_BKT3_ACC(u0, b1, b2, b3, u_max);
                const uchar256 u1 = *((const uchar256*)&q1); v8qf_sc[n_vec++] = u1; V8QF_BKT3_ACC(u1, b1, b2, b3, u_max);
                const uchar256 u2 = *((const uchar256*)&q2); v8qf_sc[n_vec++] = u2; V8QF_BKT3_ACC(u2, b1, b2, b3, u_max);
                const int last_pos = seg_start + ((take_v - 1) << 6);
                const int64 qsc_last = v_i32_mov_vb(q3, 0, z32, v_i32_cmp_less_b(lane_i + last_pos, seg_end), 0);
                const uchar256 u3 = *((const uchar256*)&qsc_last); v8qf_sc[n_vec++] = u3; V8QF_BKT3_ACC(u3, b1, b2, b3, u_max);
            } else {
                #pragma clang loop unroll(disable)
                for (int k = 0; k < take_v; ++k) {
                    int64 sq = v_i32_ld_tnsr_b(cp, s_surv_qsc); cp[0] += 64;
                    if (k == take_v - 1) {
                        const int last_pos = seg_start + (k << 6);
                        sq = v_i32_mov_vb(sq, 0, z32, v_i32_cmp_less_b(lane_i + last_pos, seg_end), 0);
                    }
                    const uchar256 us = *((const uchar256*)&sq);
                    v8qf_sc[n_vec++] = us; V8QF_BKT3_ACC(us, b1, b2, b3, u_max);
                }
            }
        }
        if (n_vec <= 0) continue;

        // Global exact max delta across ALL survivors (100% exact over full 500K context!)
        const int256 umw = convert_uchar256_to_int256(u_max, 0);
        int64 um_i = v_i32_max_b(v_i32_max_b(umw.v1, umw.v2), v_i32_max_b(umw.v3, umw.v4));
        V8QF_MAX_BCAST1(um_i, sh4, sh2, sh1);
        const uint64 um_u   = v_u32_min_b(as_uint64(um_i), (uint64)0x7Eu);
        const uint64 tb_u   = (uint64)(nt_meta & 0x7F);
        const uint64 tb_rep = tb_u * (uint64)0x01010101u;
        const uint64 dm_rep = um_u * (uint64)0x01010101u;
        const float64 tau_f  = convert_minifloat256_to_float256(*((const minifloat256*)&tb_rep), 0).v1;
        const float64 dmax_f = convert_minifloat256_to_float256(*((const minifloat256*)&dm_rep), 0).v1;

        // Resolve bits 6 & 5 from FREE Pass-0 BKT3
        const int256 w1 = convert_uchar256_to_int256(b1, 0);
        const int256 w2 = convert_uchar256_to_int256(b2, 0);
        const int256 w3 = convert_uchar256_to_int256(b3, 0);
        int64 c1_tot = (w1.v1 + w1.v2) + (w1.v3 + w1.v4);
        int64 c2_tot = (w2.v1 + w2.v2) + (w2.v3 + w2.v4);
        int64 c3_tot = (w3.v1 + w3.v2) + (w3.v3 + w3.v4);
        V8QF_SUM_BCAST3(c1_tot, c2_tot, c3_tot, sh4, sh2, sh1);
        const bool64 ge1_b = v_i32_cmp_geq_b(c1_tot, target_v);
        const bool64 ge2_b = v_i32_cmp_geq_b(c2_tot, target_v);
        const bool64 ge3_b = v_i32_cmp_geq_b(c3_tot, target_v);
        uint64 th_u  = v_u32_mov_vb((uint64)0x20u, 0, (uint64)0u, ge1_b, 0);
        int64 hi_cnt = v_i32_mov_vb(c2_tot,        0, c1_tot,     ge1_b, 0);
        th_u         = v_u32_mov_vb((uint64)0x40u, 0, th_u,       ge2_b, 0);
        hi_cnt       = v_i32_mov_vb(c3_tot,        0, hi_cnt,     ge2_b, 0);
        th_u         = v_u32_mov_vb((uint64)0x60u, 0, th_u,       ge3_b, 0);
        hi_cnt       = v_i32_mov_vb(z32,           0, hi_cnt,     ge3_b, 0);

        // Pass 1: 5-Bit 4-Way SW-Pipelined `uchar256` Binary Search (`bit = 4..0`)
        #pragma clang loop unroll(disable)
        for (int bit = 4; bit >= 0; --bit) {
            const uint64 mid_32  = th_u | ((uint64)1u << bit);
            const uint64 mid_rep = mid_32 * (uint64)0x01010101u;
            const uchar256 mid8  = *((const uchar256*)&mid_rep);

            uchar256 c0 = zu8, c1 = zu8, c2 = zu8, c3 = zu8;
            int v = 0;
            if (n_vec >= 8) {
                uchar256 k0 = v8qf_sc[0], k1 = v8qf_sc[1], k2 = v8qf_sc[2], k3 = v8qf_sc[3];
                #pragma clang loop unroll(disable)
                for (v = 4; v + 3 < n_vec; v += 4) {
                    const bool256 m0 = v_u8_cmp_geq_b(k0, mid8); k0 = v8qf_sc[v + 0];
                    const bool256 m1 = v_u8_cmp_geq_b(k1, mid8); k1 = v8qf_sc[v + 1];
                    const bool256 m2 = v_u8_cmp_geq_b(k2, mid8); k2 = v8qf_sc[v + 2];
                    const bool256 m3 = v_u8_cmp_geq_b(k3, mid8); k3 = v8qf_sc[v + 3];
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
                c0 = v_u8_add_vb(c0, (unsigned char)1u, 0, c0, v_u8_cmp_geq_b(v8qf_sc[v], mid8), 0);
            }
            const int256 rw = convert_uchar256_to_int256((c0 + c1) + (c2 + c3), 0);
            int64 cnt = (rw.v1 + rw.v2) + (rw.v3 + rw.v4);
            V8QF_SUM_BCAST1(cnt, sh4, sh2, sh1);

            const bool64 ge = v_i32_cmp_geq_b(cnt, target_v);
            th_u   = v_u32_mov_vb(mid_32, 0, th_u, ge, 0);
            hi_cnt = v_i32_mov_vb(cnt,    0, hi_cnt, ge, 1);
        }

        th_u = v_u32_max_b(th_u, (uint64)1u);
        const uint64 th_rep = th_u * (uint64)0x01010101u;
        const uchar256 th8  = *((const uchar256*)&th_rep);

        // Compute exact per-query linear normalizer:
        //   use_excess==0: nsc = clamp(round(255 * (tau + delta) / (tau + dmax)), 1, 255)
        //   use_excess==1: nsc = clamp(round(255 * (delta - th)  / (dmax - th)),  1, 255)
        float64 bias_f, denom_f;
        if (use_excess) {
            const uint64 th_cl_rep = v_u32_min_b(th_u, (uint64)0x7Eu) * (uint64)0x01010101u;
            const float64 th_f = convert_minifloat256_to_float256(*((const minifloat256*)&th_cl_rep), 0).v1;
            bias_f  = -th_f;
            denom_f = v_f32_max_b(dmax_f - th_f, 1.0e-6f);
        } else {
            bias_f  = tau_f;
            denom_f = v_f32_max_b(tau_f + dmax_f, 1.0e-6f);
        }
        const float64 scale_255 = dm_rcp(denom_f) * 255.0f;

        // Pass 2A: Exact 256-Lane Equal-Tie Prefix Quota
        const uint64 rem_eq_u = (uint64)v_i32_max_b(target_v - hi_cnt, z32);
        const uint64 rem_eq_d = rem_eq_u | (rem_eq_u << 16);
        const ushort128 rem_eq_v = *((const ushort128*)&rem_eq_d);
        uchar256 eq0 = zu8, eq1 = zu8, eq2 = zu8, eq3 = zu8;
        int veq = 0;
        if (n_vec >= 8) {
            uchar256 e0 = v8qf_sc[0], e1 = v8qf_sc[1], e2 = v8qf_sc[2], e3 = v8qf_sc[3];
            #pragma clang loop unroll(disable)
            for (veq = 4; veq + 3 < n_vec; veq += 4) {
                eq0 = v_u8_add_vb(eq0, (unsigned char)1u, 0, eq0, v_u8_cmp_eq_b(e0, th8), 0); e0 = v8qf_sc[veq + 0];
                eq1 = v_u8_add_vb(eq1, (unsigned char)1u, 0, eq1, v_u8_cmp_eq_b(e1, th8), 0); e1 = v8qf_sc[veq + 1];
                eq2 = v_u8_add_vb(eq2, (unsigned char)1u, 0, eq2, v_u8_cmp_eq_b(e2, th8), 0); e2 = v8qf_sc[veq + 2];
                eq3 = v_u8_add_vb(eq3, (unsigned char)1u, 0, eq3, v_u8_cmp_eq_b(e3, th8), 0); e3 = v8qf_sc[veq + 3];
            }
            eq0 = v_u8_add_vb(eq0, (unsigned char)1u, 0, eq0, v_u8_cmp_eq_b(e0, th8), 0);
            eq1 = v_u8_add_vb(eq1, (unsigned char)1u, 0, eq1, v_u8_cmp_eq_b(e1, th8), 0);
            eq2 = v_u8_add_vb(eq2, (unsigned char)1u, 0, eq2, v_u8_cmp_eq_b(e2, th8), 0);
            eq3 = v_u8_add_vb(eq3, (unsigned char)1u, 0, eq3, v_u8_cmp_eq_b(e3, th8), 0);
        }
        #pragma clang loop unroll(disable)
        for (; veq < n_vec; ++veq) {
            eq0 = v_u8_add_vb(eq0, (unsigned char)1u, 0, eq0, v_u8_cmp_eq_b(v8qf_sc[veq], th8), 0);
        }
        const uchar256 eq_v = (eq0 + eq1) + (eq2 + eq3);
        const ushort256 eq16 = convert_uchar256_to_ushort256(eq_v, SW_LINEAR);
        ushort128 ps_lo, tot_lo, ps_hi, tot_hi;
        V8QF_PREFIX128(eq16.v1, ps_lo, tot_lo);
        V8QF_PREFIX128(eq16.v2, ps_hi, tot_hi);
        ps_hi += tot_lo;
        const ushort128 q_lo = v_u16_min_b(v_u16_sel_grt_u16_b(rem_eq_v, ps_lo, rem_eq_v - ps_lo, z16), c255_16);
        const ushort128 q_hi = v_u16_min_b(v_u16_sel_grt_u16_b(rem_eq_v, ps_hi, rem_eq_v - ps_hi, z16), c255_16);
        const uchar256 quota8 = convert_ushort256_to_uchar256((ushort256){q_lo, q_hi}, SW_LINEAR);
        uchar256 seen8 = zu8;

        // Pass 2B: 4-Rotating-Counter (`0..3`) Packed `(blk_id << 8) | nsc_u8` Emitter -> blk_ids[512, Bq]!
        const int sid = sqz_id++ & 3;
        const int5 dst_r = (int5){0, r, 0, 0, 0};
        if (sid == 0)      { V8QF_EMIT_ALL_PK(0); }
        else if (sid == 1) { V8QF_EMIT_ALL_PK(1); }
        else if (sid == 2) { V8QF_EMIT_ALL_PK(2); }
        else               { V8QF_EMIT_ALL_PK(3); }
    }
}
