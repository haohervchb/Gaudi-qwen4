// SPDX-License-Identifier: Apache-2.0
// Prefill v5.5 Direct-SCAL Gaudi2 TPC-C Kernel:
//   500K Exact Full-Scan FP8->FP8 Indexer — Ultra-Fast 4-Way Pipelined Binary Search +
//   0-Branch Hoisted-SID 2-Way Interleaved `V5FF_MAX_VEC=240` Finalizer (`opt_pf_v5_idx_f8_fin.o`).
//
// Tensors (4, dim 0 fastest):
//   0 s_surv_pid I32 [S_cap, Bq]  survivor pair IDs (`blk_id >> 1`)
//   1 s_surv_psc I32 [S_cap, Bq]  packed pair scores `(sc_odd << 16) | sc_even` (0 = empty)
//   2 s_meta     I32 [64, Bq]     SRAM per-row state: [0]=slot0 (-1=done), [1]=tau, [2]=n_vis, [3]=n_seg, [4+k]=(st<<16)|en
//   3 blk_ids    I32 [512, Bq]    Output block IDs (written iff flags == 0)
// SRFs (2):
//   S0 int flags (0 = final emit blk_ids, 1 = fast midpoint compact)
//   S1 int n_seg_arg (> 0 => fixed segment count written by init + scans; <= 0 => read s_meta[3])
// Grid: dim 1 = row r in [0 .. Bq) -> add_tpc(..., Bq, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

#define V5FF_MAX_VEC 240  // up to 15,360 pairs = 30,720 blocks (60 KiB VLM, ZERO truncation with c=0!)
#define V5FF_K_BLK   512

__local__ ushort128 v5ff_sc[V5FF_MAX_VEC];
__local__ int       v5ff_seg_st[32];
__local__ int       v5ff_seg_nv[32];

#define V5FF_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                       \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                   \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                      \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                        \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                        \
} while (0)

#define V5FF_SUM_BCAST3(V0, V1, V2, SH4, SH2, SH1) do {                                              \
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

#define V5FF_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                      \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                       \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define V5FF_SHUF_U16(X, MAP)                                                                        \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define V5FF_PREFIX128(C_IN, EXC_OUT, TOT_OUT) do {                                                  \
    ushort128 ps__ = (C_IN);                                                                         \
    ps__ = v_u16_add_vb(ps__, V5FF_SHUF_U16(ps__, sr2),  0, ps__, ge1, 0);                           \
    ps__ = v_u16_add_vb(ps__, V5FF_SHUF_U16(ps__, sr4),  0, ps__, ge2, 0);                           \
    ps__ = v_u16_add_vb(ps__, V5FF_SHUF_U16(ps__, sr8),  0, ps__, ge4, 0);                           \
    ps__ = v_u16_add_vb(ps__, V5FF_SHUF_U16(ps__, sr16), 0, ps__, ge8, 0);                           \
    const ushort128 gtot__ = V5FF_SHUF_U16(ps__, sh_b15);                                            \
    const ushort128 gsw__  = v_u16_mov_group_b(gtot__, DM_ALL_MASK, DM_SWAP_GRP, 0);                 \
    ps__ = v_u16_add_vb(ps__, gsw__, 0, ps__, is_g0, 1);                                             \
    ushort128 dgt__ = gtot__ + gsw__;                                                                \
    dgt__ += V5FF_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                 \
    dgt__ += V5FF_DG_U16(dgt__, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                 \
    ps__ += V5FF_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                  \
    (EXC_OUT) = ps__ - (C_IN);                                                                       \
    (TOT_OUT) = V5FF_DG_U16(dgt__, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                              \
} while (0)

#define V5FF_BKT3_ACC(U, B1, B2, B3) do {                                                            \
    (B1) = v_i16_add_vb((B1), 1, 0, (B1), v_u16_cmp_geq_b((U), bk1), 0);                             \
    (B2) = v_i16_add_vb((B2), 1, 0, (B2), v_u16_cmp_geq_b((U), bk2), 0);                             \
    (B3) = v_i16_add_vb((B3), 1, 0, (B3), v_u16_cmp_geq_b((U), bk3), 0);                             \
} while (0)

#define V5FF_EMIT_PAIR_TIGHT(SID_C, PC0, PC1, U0, U1) do {                                           \
    const bool128 igt0__ = v_u16_cmp_grt_b((U0), th16);                                              \
    const bool128 ieq0__ = v_u16_cmp_eq_b((U0), th16);                                               \
    const bool128 igt1__ = v_u16_cmp_grt_b((U1), th16);                                              \
    const bool128 ieq1__ = v_u16_cmp_eq_b((U1), th16);                                               \
    const bool128 tk0__  = igt0__ | (ieq0__ & v_u16_cmp_less_b(seen, quota));                        \
    seen = v_u16_add_vb(seen, (unsigned short)1u, 0, seen, ieq0__, 0);                               \
    const short128 m16_0__ = v_i16_mov_vb((short128)-1, 0, (short128)0, tk0__, 0);                   \
    const bool128 tk1__  = igt1__ | (ieq1__ & v_u16_cmp_less_b(seen, quota));                        \
    seen = v_u16_add_vb(seen, (unsigned short)1u, 0, seen, ieq1__, 0);                               \
    const short128 m16_1__ = v_i16_mov_vb((short128)-1, 0, (short128)0, tk1__, 0);                   \
    const int128  m32_0__ = convert_short128_to_int128(m16_0__, 0);                                  \
    const int128  m32_1__ = convert_short128_to_int128(m16_1__, 0);                                  \
    const int64   b_ev0__ = (PC0) << 1, b_ev1__ = (PC1) << 1;                                        \
    const bool256 bev0__  = v_i8_cmp_neq_b(*((const char256*)&m32_0__.v1), z8);                      \
    const bool256 bod0__  = v_i8_cmp_neq_b(*((const char256*)&m32_0__.v2), z8);                      \
    const bool256 bev1__  = v_i8_cmp_neq_b(*((const char256*)&m32_1__.v1), z8);                      \
    const bool256 bod1__  = v_i8_cmp_neq_b(*((const char256*)&m32_1__.v2), z8);                      \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), b_ev0__,     0, bev0__, 0);                           \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), b_ev0__ | 1, 0, bod0__, 0);                           \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), b_ev1__,     0, bev1__, 0);                           \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), b_ev1__ | 1, 0, bod1__, 0);                           \
} while (0)

#define V5FF_EMIT_ONE_TIGHT(SID_C, PC0, U0) do {                                                     \
    const bool128 igt0__ = v_u16_cmp_grt_b((U0), th16);                                              \
    const bool128 ieq0__ = v_u16_cmp_eq_b((U0), th16);                                               \
    const bool128 tk0__  = igt0__ | (ieq0__ & v_u16_cmp_less_b(seen, quota));                        \
    seen = v_u16_add_vb(seen, (unsigned short)1u, 0, seen, ieq0__, 0);                               \
    const short128 m16_0__ = v_i16_mov_vb((short128)-1, 0, (short128)0, tk0__, 0);                   \
    const int128  m32_0__ = convert_short128_to_int128(m16_0__, 0);                                  \
    const int64   b_ev0__ = (PC0) << 1;                                                              \
    const bool256 bev0__  = v_i8_cmp_neq_b(*((const char256*)&m32_0__.v1), z8);                      \
    const bool256 bod0__  = v_i8_cmp_neq_b(*((const char256*)&m32_0__.v2), z8);                      \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), b_ev0__,     0, bev0__, 0);                           \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), b_ev0__ | 1, 0, bod0__, 0);                           \
} while (0)

// 0-Branch 4-Deep SW-Pipelined 2-Way Interleaved Emitter (compile-time SID_C = 0 or 1, .text < 32 KiB!)
#define V5FF_EMIT_ALL_TIGHT(SID_C) do {                                                              \
    reset_sqz_cntr((SID_C), 0);                                                                      \
    int vi = 0;                                                                                      \
    _Pragma("clang loop unroll(disable)")                                                            \
    for (int asg = 0; asg < n_act_seg; ++asg) {                                                      \
        int5 cp = (int5){v5ff_seg_st[asg], r, 0, 0, 0};                                              \
        const int nv = v5ff_seg_nv[asg];                                                             \
        if (nv >= 4) {                                                                               \
            int64 p0 = v_i32_ld_tnsr_b(cp, s_surv_pid); cp[0] += 64;                                 \
            int64 p1 = v_i32_ld_tnsr_b(cp, s_surv_pid); cp[0] += 64;                                 \
            int64 p2 = v_i32_ld_tnsr_b(cp, s_surv_pid); cp[0] += 64;                                 \
            int64 p3 = v_i32_ld_tnsr_b(cp, s_surv_pid); cp[0] += 64;                                 \
            int k = 0;                                                                               \
            _Pragma("clang loop unroll(disable)")                                                    \
            for (; k + 5 < nv; k += 2) {                                                             \
                const int64 a0 = p0, a1 = p1; p0 = p2; p1 = p3;                                      \
                p2 = v_i32_ld_tnsr_b(cp, s_surv_pid); cp[0] += 64;                                   \
                p3 = v_i32_ld_tnsr_b(cp, s_surv_pid); cp[0] += 64;                                   \
                const ushort128 u0 = v5ff_sc[vi + 0], u1 = v5ff_sc[vi + 1]; vi += 2;                 \
                V5FF_EMIT_PAIR_TIGHT((SID_C), a0, a1, u0, u1);                                       \
            }                                                                                        \
            if (k + 4 < nv) {                                                                        \
                const int64 a0 = p0; p0 = p1; p1 = p2; p2 = p3;                                      \
                p3 = v_i32_ld_tnsr_b(cp, s_surv_pid);                                                \
                const ushort128 u0 = v5ff_sc[vi++];                                                  \
                V5FF_EMIT_ONE_TIGHT((SID_C), a0, u0);                                                \
            }                                                                                        \
            { const ushort128 u0 = v5ff_sc[vi + 0], u1 = v5ff_sc[vi + 1]; vi += 2; V5FF_EMIT_PAIR_TIGHT((SID_C), p0, p1, u0, u1); } \
            { const ushort128 u0 = v5ff_sc[vi + 0], u1 = v5ff_sc[vi + 1]; vi += 2; V5FF_EMIT_PAIR_TIGHT((SID_C), p2, p3, u0, u1); } \
        } else {                                                                                     \
            int64 tp0 = v_i32_ld_tnsr_b(cp, s_surv_pid); cp[0] += 64;                                \
            int64 tp1 = (nv > 1) ? v_i32_ld_tnsr_b(cp, s_surv_pid) : tp0; cp[0] += 64;               \
            int64 tp2 = (nv > 2) ? v_i32_ld_tnsr_b(cp, s_surv_pid) : tp1;                            \
            _Pragma("clang loop unroll(disable)")                                                    \
            for (int k = 0; k < nv; ++k) {                                                           \
                const int64 pc = tp0; tp0 = tp1; tp1 = tp2;                                          \
                const ushort128 u0 = v5ff_sc[vi++];                                                  \
                V5FF_EMIT_ONE_TIGHT((SID_C), pc, u0);                                                \
            }                                                                                        \
        }                                                                                            \
    }                                                                                                \
    v_i32_st_tnsr_sqz(dst_r, blk_ids, (SID_C), (int64)0, SW_FLUSH, (bool256)0, 0);                   \
} while (0)

void main(tensor s_surv_pid, tensor s_surv_psc, tensor s_meta, tensor blk_ids, int flags, int n_seg_arg) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int is_compact = flags & 1;
    const int S_cap = get_dim_size(s_surv_pid, 0);
    const int64 S_cap_v = (int64)S_cap;

    const int64 lane_i  = (int64)V_LANE_ID_32;
    const uint64 lanes_u = (uint64)lane_i;
    const uint64 l8_u   = lanes_u & 7u;
    const uint64 sh4_u  = ((l8_u ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 sh2_u  = ((l8_u ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 sh1_u  = ((l8_u ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4  = *((const uchar256*)&sh4_u);
    const uchar256 sh2  = *((const uchar256*)&sh2_u);
    const uchar256 sh1  = *((const uchar256*)&sh1_u);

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
    const char256   z8    = (char256)0;
    const int64 target_v  = (int64)V5FF_K_BLK;
    int sqz_id = 0;

    int r_init = start[1];
    int slot0_c = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r_init, 0, 0, 0}, s_meta));
    int tau0_c  = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r_init, 0, 0, 0}, s_meta));
    int n_vis_c = s_i32_ld_g((__global__ int*)gen_addr((int5){2, r_init, 0, 0, 0}, s_meta));
    int n_seg_c = (n_seg_arg > 0) ? n_seg_arg : s_i32_ld_g((__global__ int*)gen_addr((int5){3, r_init, 0, 0, 0}, s_meta));

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const int slot0 = slot0_c;
        const int tau0  = tau0_c;
        const int n_vis = n_vis_c;
        const int n_seg = n_seg_c;
        const int rn = r + 1;
        if (rn < end[1]) {
            slot0_c = s_i32_ld_g((__global__ int*)gen_addr((int5){0, rn, 0, 0, 0}, s_meta));
            tau0_c  = s_i32_ld_g((__global__ int*)gen_addr((int5){1, rn, 0, 0, 0}, s_meta));
            n_vis_c = s_i32_ld_g((__global__ int*)gen_addr((int5){2, rn, 0, 0, 0}, s_meta));
            if (n_seg_arg <= 0) n_seg_c = s_i32_ld_g((__global__ int*)gen_addr((int5){3, rn, 0, 0, 0}, s_meta));
        }
        if ((slot0 <= 0) | (n_seg <= 0)) continue;

        const int tight = (tau0 >= 0x3E00);
        unsigned short b0_s, step;
        int n_bits;
        if (tau0 >= 0x4200) {
            b0_s = (unsigned short)(tau0 & ~0xFF); step = (unsigned short)0x0100u; n_bits = 8;
        } else {
            b0_s = (unsigned short)0x3E00u;        step = (unsigned short)0x0200u; n_bits = 9;
        }
        const unsigned short bk1 = b0_s + (tight ? step : (unsigned short)0u);
        const unsigned short bk2 = bk1 + step;
        const unsigned short bk3 = bk2 + step;

        // Pass 0: Score-Only 4-Deep SW-Pipelined Streaming (`s_surv_psc` -> `v5ff_sc`)
        int n_vec = 0;
        int n_act_seg = 0;
        short128 b1 = 0, b2 = 0, b3 = 0;
        int pk_c = s_i32_ld_g((__global__ int*)gen_addr((int5){4, r, 0, 0, 0}, s_meta));
        #pragma clang loop unroll(disable)
        for (int sg = 0; sg < n_seg; ++sg) {
            const int pk = pk_c;
            if (sg + 1 < n_seg) {
                pk_c = s_i32_ld_g((__global__ int*)gen_addr((int5){5 + sg, r, 0, 0, 0}, s_meta));
            }
            const int seg_start = (pk >> 16) & 0xffff;
            const int seg_end   = pk & 0xffff;
            if (seg_start >= seg_end || n_vec >= V5FF_MAX_VEC) continue;
            const int seg_nvec = (seg_end - seg_start + 63) >> 6;
            const int take_v = (n_vec + seg_nvec <= V5FF_MAX_VEC) ? seg_nvec : (V5FF_MAX_VEC - n_vec);
            v5ff_seg_st[n_act_seg] = seg_start;
            v5ff_seg_nv[n_act_seg] = take_v;
            ++n_act_seg;

            int5 cp = (int5){seg_start, r, 0, 0, 0};
            if (take_v >= 4) {
                int64 psc0 = v_i32_ld_tnsr_b(cp, s_surv_psc); cp[0] += 64;
                int64 psc1 = v_i32_ld_tnsr_b(cp, s_surv_psc); cp[0] += 64;
                int64 psc2 = v_i32_ld_tnsr_b(cp, s_surv_psc); cp[0] += 64;
                int64 psc3 = v_i32_ld_tnsr_b(cp, s_surv_psc); cp[0] += 64;
                const int full_v = take_v - 4;
                #pragma clang loop unroll(disable)
                for (int k = 0; k < full_v; ++k) {
                    const int64 spsc = psc0; psc0 = psc1; psc1 = psc2; psc2 = psc3;
                    psc3 = v_i32_ld_tnsr_b(cp, s_surv_psc); cp[0] += 64;
                    const ushort128 u = *((const ushort128*)&spsc);
                    v5ff_sc[n_vec++] = u;
                    V5FF_BKT3_ACC(u, b1, b2, b3);
                }
                { const ushort128 u = *((const ushort128*)&psc0); v5ff_sc[n_vec++] = u; V5FF_BKT3_ACC(u, b1, b2, b3); }
                { const ushort128 u = *((const ushort128*)&psc1); v5ff_sc[n_vec++] = u; V5FF_BKT3_ACC(u, b1, b2, b3); }
                { const ushort128 u = *((const ushort128*)&psc2); v5ff_sc[n_vec++] = u; V5FF_BKT3_ACC(u, b1, b2, b3); }
                {
                    const int last_pos = seg_start + ((take_v - 1) << 6);
                    const int64 psc_last = v_i32_mov_vb(psc3, 0, (int64)0, v_i32_cmp_less_b(lane_i + last_pos, seg_end), 0);
                    const ushort128 u_last = *((const ushort128*)&psc_last);
                    v5ff_sc[n_vec++] = u_last;
                    V5FF_BKT3_ACC(u_last, b1, b2, b3);
                }
            } else {
                int64 psc0 = v_i32_ld_tnsr_b(cp, s_surv_psc); cp[0] += 64;
                int64 psc1 = (take_v > 1) ? v_i32_ld_tnsr_b(cp, s_surv_psc) : psc0; cp[0] += 64;
                int64 psc2 = (take_v > 2) ? v_i32_ld_tnsr_b(cp, s_surv_psc) : psc1;
                #pragma clang loop unroll(disable)
                for (int k = 0; k < take_v; ++k) {
                    int64 spsc = psc0; psc0 = psc1; psc1 = psc2;
                    if (k == take_v - 1) {
                        const int last_pos = seg_start + (k << 6);
                        spsc = v_i32_mov_vb(spsc, 0, (int64)0, v_i32_cmp_less_b(lane_i + last_pos, seg_end), 0);
                    }
                    const ushort128 u = *((const ushort128*)&spsc);
                    v5ff_sc[n_vec++] = u;
                    V5FF_BKT3_ACC(u, b1, b2, b3);
                }
            }
        }
        if (n_vec <= 0) continue;

        const int128 w1 = convert_short128_to_int128(b1, 0);
        const int128 w2 = convert_short128_to_int128(b2, 0);
        const int128 w3 = convert_short128_to_int128(b3, 0);
        int64 s1 = w1.v1 + w1.v2, s2 = w2.v1 + w2.v2, s3 = w3.v1 + w3.v2;
        V5FF_SUM_BCAST3(s1, s2, s3, sh4, sh2, sh1);

        const bool64 lo_row_b = v_i32_cmp_less_b(s1, target_v);
        uint64 th_u = tight ? (uint64)b0_s : (uint64)0u;
        int64 hi_cnt = s1;
        {
            const bool64 g1 = v_i32_cmp_geq_b(s1, target_v);
            th_u = v_u32_mov_vb((uint64)bk1, 0, th_u, g1, 0); hi_cnt = v_i32_mov_vb(s2,       0, hi_cnt, g1, 0);
            const bool64 g2 = v_i32_cmp_geq_b(s2, target_v);
            th_u = v_u32_mov_vb((uint64)bk2, 0, th_u, g2, 0); hi_cnt = v_i32_mov_vb(s3,       0, hi_cnt, g2, 0);
            const bool64 g3 = v_i32_cmp_geq_b(s3, target_v);
            th_u = v_u32_mov_vb((uint64)bk3, 0, th_u, g3, 0); hi_cnt = v_i32_mov_vb((int64)0, 0, hi_cnt, g3, 0);
        }

        // Pass 1: 4-Way SW-Pipelined 1-Bit Binary Search (2.25 cyc/vec!)
        #pragma clang loop unroll(disable)
        for (int bit = n_bits - 1; bit >= 0; --bit) {
            const uint64 mid_32 = th_u | ((uint64)1u << bit);
            const uint64 mid_d  = mid_32 | (mid_32 << 16);
            const ushort128 mid16 = *((const ushort128*)&mid_d);

            short128 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            int v = 0;
            if (n_vec >= 8) {
                ushort128 k0 = v5ff_sc[0], k1 = v5ff_sc[1], k2 = v5ff_sc[2], k3 = v5ff_sc[3];
                #pragma clang loop unroll(disable)
                for (v = 4; v + 3 < n_vec; v += 4) {
                    const ushort128 n0 = v5ff_sc[v + 0], n1 = v5ff_sc[v + 1];
                    const ushort128 n2 = v5ff_sc[v + 2], n3 = v5ff_sc[v + 3];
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
            }
            #pragma clang loop unroll(disable)
            for (; v < n_vec; ++v) {
                c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(v5ff_sc[v], mid16), 0);
            }
            const int128 rw = convert_short128_to_int128((c0 + c1) + (c2 + c3), 0);
            int64 cnt = rw.v1 + rw.v2;
            V5FF_SUM_BCAST1(cnt, sh4, sh2, sh1);

            const bool64 ge = v_i32_cmp_geq_b(cnt, target_v);
            th_u   = v_u32_mov_vb(mid_32, 0, th_u, ge, 0);
            hi_cnt = v_i32_mov_vb(cnt,    0, hi_cnt, ge, 1);
        }

        if (!tight) {
            th_u   = v_u32_mov_vb((uint64)1u, 0, v_u32_max_b(th_u, (uint64)1u), lo_row_b, 0);
            hi_cnt = v_i32_mov_vb(s1,         0, hi_cnt, lo_row_b, 0);
        } else {
            th_u = v_u32_max_b(th_u, (uint64)1u);
        }
        const uint64 th_d = th_u | (th_u << 16);
        const ushort128 th16 = *((const ushort128*)&th_d);
        const int64 lo_mask32 = v_i32_mov_vb((int64)0x3E003E00, 0, (int64)0, lo_row_b, 0);
        const ushort128 lo_cut16 = *((const ushort128*)&lo_mask32);
        // Save exact global Top-512 threshold to `s_meta[63, r]` for next-QT `f8_hint_init` (1 instruction!)
        if (!is_compact) {
            v_i32_st_tnsr_partial((int5){63, r, 0, 0, 0}, s_meta, as_int64(th_u), 0, 0);
        }

        const int sid = sqz_id++ & 1;
        const int5 dst_r = (int5){0, r, 0, 0, 0};

        if (!is_compact) {
            const uint64 rem_eq_32 = (uint64)v_i32_max_b(target_v - hi_cnt, (int64)0);
            const uint64 rem_eq_d = rem_eq_32 | (rem_eq_32 << 16);
            const ushort128 rem_eq_v = *((const ushort128*)&rem_eq_d);

            ushort128 eq0 = z16, eq1 = z16, eq2 = z16, eq3 = z16;
            int veq = 0;
            if (tight) {
                #pragma clang loop unroll(disable)
                for (; veq + 3 < n_vec; veq += 4) {
                    eq0 = v_u16_add_vb(eq0, (unsigned short)1u, 0, eq0, v_u16_cmp_eq_b(v5ff_sc[veq + 0], th16), 0);
                    eq1 = v_u16_add_vb(eq1, (unsigned short)1u, 0, eq1, v_u16_cmp_eq_b(v5ff_sc[veq + 1], th16), 0);
                    eq2 = v_u16_add_vb(eq2, (unsigned short)1u, 0, eq2, v_u16_cmp_eq_b(v5ff_sc[veq + 2], th16), 0);
                    eq3 = v_u16_add_vb(eq3, (unsigned short)1u, 0, eq3, v_u16_cmp_eq_b(v5ff_sc[veq + 3], th16), 0);
                }
                #pragma clang loop unroll(disable)
                for (; veq < n_vec; ++veq) {
                    eq0 = v_u16_add_vb(eq0, (unsigned short)1u, 0, eq0, v_u16_cmp_eq_b(v5ff_sc[veq], th16), 0);
                }
            } else {
                #pragma clang loop unroll(disable)
                for (; veq < n_vec; ++veq) {
                    const ushort128 k = v5ff_sc[veq];
                    const ushort128 e = v_u16_sel_less_u16_b(k, lo_cut16, v_u16_min_b(k, one16), k);
                    eq0 = v_u16_add_vb(eq0, (unsigned short)1u, 0, eq0, v_u16_cmp_eq_b(e, th16), 0);
                }
            }
            ushort128 ps_lane, tot_lane;
            V5FF_PREFIX128((eq0 + eq1) + (eq2 + eq3), ps_lane, tot_lane);
            const ushort128 quota = v_u16_sel_grt_u16_b(rem_eq_v, ps_lane, rem_eq_v - ps_lane, z16);
            ushort128 seen = z16;

            if (tight) {
                if (sid == 0) { V5FF_EMIT_ALL_TIGHT(0); }
                else          { V5FF_EMIT_ALL_TIGHT(1); }
            } else {
                reset_sqz_cntr(0, 0);
                int vi = 0;
                #pragma clang loop unroll(disable)
                for (int asg = 0; asg < n_act_seg; ++asg) {
                    int5 cp = (int5){v5ff_seg_st[asg], r, 0, 0, 0};
                    const int nv = v5ff_seg_nv[asg];
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < nv; ++k) {
                        const int64 pc = v_i32_ld_tnsr_b(cp, s_surv_pid); cp[0] += 64;
                        const ushort128 raw = v5ff_sc[vi++];
                        const ushort128 u = v_u16_sel_less_u16_b(raw, lo_cut16, v_u16_min_b(raw, one16), raw);
                        V5FF_EMIT_ONE_TIGHT(0, pc, u);
                    }
                }
                v_i32_st_tnsr_sqz(dst_r, blk_ids, 0, (int64)0, SW_FLUSH, (bool256)0, 0);
            }
        } else {
            // Compact fallback (uses counters 4..7 so never overlaps emit)
            const int cp_id = sid & 1;
            if (cp_id == 0) { reset_sqz_cntr(4, 0); reset_sqz_cntr(5, 0); }
            else            { reset_sqz_cntr(6, 0); reset_sqz_cntr(7, 0); }
            int64 pair_acc = (int64)0;
            int vi = 0;
            #pragma clang loop unroll(disable)
            for (int asg = 0; asg < n_act_seg; ++asg) {
                int5 cp = (int5){v5ff_seg_st[asg], r, 0, 0, 0};
                const int nv = v5ff_seg_nv[asg];
                #pragma clang loop unroll(disable)
                for (int k = 0; k < nv; ++k) {
                    const int64 p0 = v_i32_ld_tnsr_b(cp, s_surv_pid); cp[0] += 64;
                    const ushort128 u = v5ff_sc[vi++];
                    const ushort128 sw = v_u16_sel_geq_u16_b(u, th16, u, z16);
                    const int64 psc = *((const int64*)&sw);
                    const int64 pm  = v_i32_sel_neq_i32_b(psc, (int64)0, (int64)-1, (int64)0);
                    const bool256 b256 = v_i8_cmp_neq_b(*((const char256*)&pm), z8);
                    pair_acc -= pm;
                    if (cp_id == 0) { v_i32_st_tnsr_sqz(dst_r, s_surv_pid, 4, p0, 0, b256, 0); v_i32_st_tnsr_sqz(dst_r, s_surv_psc, 5, psc, 0, b256, 0); }
                    else            { v_i32_st_tnsr_sqz(dst_r, s_surv_pid, 6, p0, 0, b256, 0); v_i32_st_tnsr_sqz(dst_r, s_surv_psc, 7, psc, 0, b256, 0); }
                }
            }
            if (cp_id == 0) { v_i32_st_tnsr_sqz(dst_r, s_surv_pid, 4, (int64)0, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz(dst_r, s_surv_psc, 5, (int64)0, SW_FLUSH, (bool256)0, 0); }
            else            { v_i32_st_tnsr_sqz(dst_r, s_surv_pid, 6, (int64)0, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz(dst_r, s_surv_psc, 7, (int64)0, SW_FLUSH, (bool256)0, 0); }
            V5FF_SUM_BCAST1(pair_acc, sh4, sh2, sh1);
            const int64 seg_end    = v_i32_min_b(pair_acc, S_cap_v);
            const int64 slot0_next = v_i32_min_b((seg_end + 63) & ~63, S_cap_v);
            int64 mv = as_int64(th_u);
            mv = v_i32_sel_eq_i32_b(lane_i, (int64)0, slot0_next, mv);
            mv = v_i32_sel_eq_i32_b(lane_i, (int64)2, (int64)n_vis, mv);
            mv = v_i32_sel_eq_i32_b(lane_i, (int64)3, (int64)1, mv);
            mv = v_i32_sel_eq_i32_b(lane_i, (int64)4, seg_end, mv);
            v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, s_meta, mv, 4, 0);
        }
    }
}
