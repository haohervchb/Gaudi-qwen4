// SPDX-License-Identifier: Apache-2.0
// Prefill v8 Direct-SCAL Gaudi2 TPC-C Kernel:
//   100% Pure-VPU Bitonic 2-Way Merge + Exact 256-Lane `uchar256` Normalized Top-M_sel Selector
//   + Exact Per-Query Top-512 Mask + Direct `work_meta` Writer (`opt_pf_v8_qsa_tu_merge32.o`).
//
// Zero scalar SRAM scatter (`s_i32_st_g`), zero overflow at any context length, strictly ascending `union_blks`!
//
// Tensors (9, dim 0 fastest):
//   0 h_ublks    I32 [U_h, 2*n_groups]    sorted G=16 half-group union blocks (SRAM)
//   1 h_lmask    I32 [U_h, 2*n_groups]    G=16 `(max_nsc << 16) | m16` (SRAM)
//   2 h_ucnt     I32 [2*n_groups]         G=16 half-group union counts (SRAM)
//   3 pos        I32 [T_full]             token KV positions (-1 = padded)
//   4 union_blks I32 [U_cap, n_groups]    output strictly-ascending Top-M_sel block IDs (SRAM top)
//   5 local_mask I32 [U_cap, n_groups]    output exact per-block 32-bit query Top-512 masks (SRAM)
//   6 valid_lim  I32 [32, n_groups]       output exact per-token causal token limits (SRAM top)
//   7 work_meta  I32 [B_grp*4, n_w_cap]   output Stage-2 wave schedule (SRAM top, ZERO CPU sync!)
//   8 ucnt_out   I32 [n_groups]           output selected block count per group (for opt_qsa_ug_lbits)
// SRFs (5):
//   S0 int tok_off
//   S1 int real_len
//   S2 int n_vis_max
//   S3 int M_sel      (<= U_cap; e.g. 1024, 768, 1536, 2048)
//   S4 int cfg_pack   (bits[3:0]=flags, bits[7:4]=B_grp, bits[23:8]=K_blks)
// Grid: dim 1 = cid in [0 .. 24) -> add_tpc(..., 24u, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

#define V8M_MAX_VH   64
#define V8M_MAX_V    128
#define V8M_SENT_BLK 0x0007ffff

__local__ int64    v8m_b[V8M_MAX_V];     // 32 KiB VLM: sorted block IDs
__local__ uint64   v8m_m[V8M_MAX_V];     // 32 KiB VLM: exact 32-bit masks
__local__ uchar256 v8m_sc[V8M_MAX_V/4];  //  8 KiB VLM: packed 4x64 u8 pooled scores (total 72 KiB <= 80 KiB VLM!)
__local__ int      v8m_nvis[32];
__local__ int      v8m_tcnt[32];

#define V8M_SHF16_U32(IDX16) ((((IDX16) & 7u) | (((IDX16) & 8u) << 2) | 0x80u) * 0x01010101u)

#define V8M_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                         \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                    \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                    \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                       \
    (V) += v_i32_shuffle_b((V), (SH4), 0, 0);                                                         \
    (V) += v_i32_shuffle_b((V), (SH2), 0, 0);                                                         \
    (V) += v_i32_shuffle_b((V), (SH1), 0, 0);                                                         \
} while (0)

#define V8M_OR_BCAST1(V, SH4, SH2, SH1) do {                                                          \
    (V) |= v_u32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);                    \
    (V) |= v_u32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);                    \
    (V) |= v_u32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, 0);                                       \
    (V) |= v_u32_shuffle_b((V), (SH4), 0, 0);                                                         \
    (V) |= v_u32_shuffle_b((V), (SH2), 0, 0);                                                         \
    (V) |= v_u32_shuffle_b((V), (SH1), 0, 0);                                                         \
} while (0)

#define V8M_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                        \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                        \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define V8M_SHUF_U16(X, MAP)                                                                          \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define V8M_PREFIX128(C_IN, EXC_OUT, TOT_OUT) do {                                                    \
    ushort128 ps__ = (C_IN);                                                                          \
    ps__ = v_u16_add_vb(ps__, V8M_SHUF_U16(ps__, sr2),  0, ps__, ge1, 0);                             \
    ps__ = v_u16_add_vb(ps__, V8M_SHUF_U16(ps__, sr4),  0, ps__, ge2, 0);                             \
    ps__ = v_u16_add_vb(ps__, V8M_SHUF_U16(ps__, sr8),  0, ps__, ge4, 0);                             \
    ps__ = v_u16_add_vb(ps__, V8M_SHUF_U16(ps__, sr16), 0, ps__, ge8, 0);                             \
    const ushort128 gtot__ = V8M_SHUF_U16(ps__, sh_b15);                                              \
    const ushort128 gsw__  = v_u16_mov_group_b(gtot__, DM_ALL_MASK, DM_SWAP_GRP, 0);                  \
    ps__ = v_u16_add_vb(ps__, gsw__, 0, ps__, is_g0, 1);                                              \
    ushort128 dgt__ = gtot__ + gsw__;                                                                 \
    dgt__ += V8M_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                   \
    dgt__ += V8M_DG_U16(dgt__, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                   \
    ps__  += V8M_DG_U16(dgt__, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                   \
    (EXC_OUT) = ps__ - (C_IN);                                                                        \
    (TOT_OUT) = V8M_DG_U16(dgt__, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                                \
} while (0)

#define V8M_CE2_DG(B0, M0, B1, M1, D0, D1, D2, D3, UP) do {                                           \
    const int64  _pb0 = v_i32_mov_dual_group_all_b((B0), DM_ALL_MASK, (D0), (D1), (D2), (D3), DM_ALL_DG, (B0)); \
    const uint64 _pm0 = v_u32_mov_dual_group_all_b((M0), DM_ALL_MASK, (D0), (D1), (D2), (D3), DM_ALL_DG, (M0)); \
    const int64  _pb1 = v_i32_mov_dual_group_all_b((B1), DM_ALL_MASK, (D0), (D1), (D2), (D3), DM_ALL_DG, (B1)); \
    const uint64 _pm1 = v_u32_mov_dual_group_all_b((M1), DM_ALL_MASK, (D0), (D1), (D2), (D3), DM_ALL_DG, (M1)); \
    const bool64 _sw0 = v_i32_cmp_less_vb((B0), _pb0, 0, v_i32_cmp_grt_b((B0), _pb0), (UP), 0);       \
    const bool64 _sw1 = v_i32_cmp_less_vb((B1), _pb1, 0, v_i32_cmp_grt_b((B1), _pb1), (UP), 0);       \
    (B0) = v_i32_mov_vb(_pb0, 0, (B0), _sw0, 0); (M0) = v_u32_mov_vb(_pm0, 0, (M0), _sw0, 0);         \
    (B1) = v_i32_mov_vb(_pb1, 0, (B1), _sw1, 0); (M1) = v_u32_mov_vb(_pm1, 0, (M1), _sw1, 0);         \
} while (0)

#define V8M_CE2_GRP(B0, M0, B1, M1, UP) do {                                                          \
    const int64  _pb0 = v_i32_mov_group_b((B0), DM_ALL_MASK, DM_SWAP_GRP, (B0));                      \
    const uint64 _pm0 = v_u32_mov_group_b((M0), DM_ALL_MASK, DM_SWAP_GRP, (M0));                      \
    const int64  _pb1 = v_i32_mov_group_b((B1), DM_ALL_MASK, DM_SWAP_GRP, (B1));                      \
    const uint64 _pm1 = v_u32_mov_group_b((M1), DM_ALL_MASK, DM_SWAP_GRP, (M1));                      \
    const bool64 _sw0 = v_i32_cmp_less_vb((B0), _pb0, 0, v_i32_cmp_grt_b((B0), _pb0), (UP), 0);       \
    const bool64 _sw1 = v_i32_cmp_less_vb((B1), _pb1, 0, v_i32_cmp_grt_b((B1), _pb1), (UP), 0);       \
    (B0) = v_i32_mov_vb(_pb0, 0, (B0), _sw0, 0); (M0) = v_u32_mov_vb(_pm0, 0, (M0), _sw0, 0);         \
    (B1) = v_i32_mov_vb(_pb1, 0, (B1), _sw1, 0); (M1) = v_u32_mov_vb(_pm1, 0, (M1), _sw1, 0);         \
} while (0)

#define V8M_CE2_SHF(B0, M0, B1, M1, SHF, UP) do {                                                     \
    const int64  _pb0 = v_i32_shuffle_b((B0), (SHF), 0, (B0));                                        \
    const uint64 _pm0 = v_u32_shuffle_b((M0), (SHF), 0, (M0));                                        \
    const int64  _pb1 = v_i32_shuffle_b((B1), (SHF), 0, (B1));                                        \
    const uint64 _pm1 = v_u32_shuffle_b((M1), (SHF), 0, (M1));                                        \
    const bool64 _sw0 = v_i32_cmp_less_vb((B0), _pb0, 0, v_i32_cmp_grt_b((B0), _pb0), (UP), 0);       \
    const bool64 _sw1 = v_i32_cmp_less_vb((B1), _pb1, 0, v_i32_cmp_grt_b((B1), _pb1), (UP), 0);       \
    (B0) = v_i32_mov_vb(_pb0, 0, (B0), _sw0, 0); (M0) = v_u32_mov_vb(_pm0, 0, (M0), _sw0, 0);         \
    (B1) = v_i32_mov_vb(_pb1, 0, (B1), _sw1, 0); (M1) = v_u32_mov_vb(_pm1, 0, (M1), _sw1, 0);         \
} while (0)

static inline int64 v8m_rev64_i(int64 x, uchar256 sh_rev) {
    const int64 a = v_i32_shuffle_b(x, sh_rev, 0, x);
    const int64 b = v_i32_mov_group_b(a, DM_ALL_MASK, DM_SWAP_GRP, a);
    return v_i32_mov_dual_group_all_b(b, DM_ALL_MASK, 3, 2, 1, 0, DM_ALL_DG, b);
}

static inline uint64 v8m_rev64_u(uint64 x, uchar256 sh_rev) {
    const uint64 a = v_u32_shuffle_b(x, sh_rev, 0, x);
    const uint64 b = v_u32_mov_group_b(a, DM_ALL_MASK, DM_SWAP_GRP, a);
    return v_u32_mov_dual_group_all_b(b, DM_ALL_MASK, 3, 2, 1, 0, DM_ALL_DG, b);
}

static inline int64 v8m_shr1(int64 x, uchar256 sh_r1, bool64 p_g1, bool64 p_dg, bool64 p_lo, int64 fill) {
    const int64 s_in = v_i32_shuffle_b(x, sh_r1, 0, x);
    const int64 s_g  = v_i32_mov_group_b(s_in, DM_ALL_MASK, DM_SWAP_GRP, s_in);
    const int64 s_dg = v_i32_mov_dual_group_all_b(s_g, DM_ALL_MASK, 3, 0, 1, 2, DM_ALL_DG, s_g);
    int64 r = v_i32_mov_vb(s_g,  0, s_in, p_g1, 0);
    r       = v_i32_mov_vb(s_dg, 0, r,    p_dg, 0);
    return    v_i32_mov_vb(fill, 0, r,    p_lo, 0);
}

static inline int64 v8m_shl1(int64 x, uchar256 sh_l1, bool64 p_g0, bool64 p_dg, bool64 p_l63, int64 next0) {
    const int64 s_in = v_i32_shuffle_b(x, sh_l1, 0, x);
    const int64 s_g  = v_i32_mov_group_b(s_in, DM_ALL_MASK, DM_SWAP_GRP, s_in);
    const int64 s_dg = v_i32_mov_dual_group_all_b(s_g, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, s_g);
    int64 r = v_i32_mov_vb(s_g,   0, s_in, p_g0,  0);
    r       = v_i32_mov_vb(s_dg,  0, r,    p_dg,  0);
    return    v_i32_mov_vb(next0, 0, r,    p_l63, 0);
}

static inline int64 v8m_bcast_l0(int64 x, uchar256 sh_l0) {
    const int64 v = v_i32_mov_dual_group_all_b(x, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, x);
    return v_i32_shuffle_b(v, sh_l0, 0, v);
}

static inline int64 v8m_bcast_l63(int64 x, uchar256 sh_l15) {
    const int64 v = v_i32_mov_dual_group_all_b(x, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, x);
    return v_i32_shuffle_b(v, sh_l15, 0, v);
}

#define V8M_SQZ_RESET(P) do { \
    if ((P) == 0)      { reset_sqz_cntr(0, 0); reset_sqz_cntr(1, 0); } \
    else if ((P) == 1) { reset_sqz_cntr(2, 0); reset_sqz_cntr(3, 0); } \
    else if ((P) == 2) { reset_sqz_cntr(4, 0); reset_sqz_cntr(5, 0); } \
    else               { reset_sqz_cntr(6, 0); reset_sqz_cntr(7, 0); } \
} while (0)

#define V8M_SQZ_ST(P, COORD, T_BLK, T_MSK, VAL_B, VAL_M, PRED) do { \
    if ((P) == 0)      { v_i32_st_tnsr_sqz((COORD), (T_BLK), 0, (VAL_B), 0, (PRED), 0); v_i32_st_tnsr_sqz((COORD), (T_MSK), 1, (VAL_M), 0, (PRED), 0); } \
    else if ((P) == 1) { v_i32_st_tnsr_sqz((COORD), (T_BLK), 2, (VAL_B), 0, (PRED), 0); v_i32_st_tnsr_sqz((COORD), (T_MSK), 3, (VAL_M), 0, (PRED), 0); } \
    else if ((P) == 2) { v_i32_st_tnsr_sqz((COORD), (T_BLK), 4, (VAL_B), 0, (PRED), 0); v_i32_st_tnsr_sqz((COORD), (T_MSK), 5, (VAL_M), 0, (PRED), 0); } \
    else               { v_i32_st_tnsr_sqz((COORD), (T_BLK), 6, (VAL_B), 0, (PRED), 0); v_i32_st_tnsr_sqz((COORD), (T_MSK), 7, (VAL_M), 0, (PRED), 0); } \
} while (0)

#define V8M_SQZ_FLUSH(P, COORD, T_BLK, T_MSK) do { \
    if ((P) == 0)      { v_i32_st_tnsr_sqz((COORD), (T_BLK), 0, z_i, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((COORD), (T_MSK), 1, z_i, SW_FLUSH, (bool256)0, 0); } \
    else if ((P) == 1) { v_i32_st_tnsr_sqz((COORD), (T_BLK), 2, z_i, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((COORD), (T_MSK), 3, z_i, SW_FLUSH, (bool256)0, 0); } \
    else if ((P) == 2) { v_i32_st_tnsr_sqz((COORD), (T_BLK), 4, z_i, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((COORD), (T_MSK), 5, z_i, SW_FLUSH, (bool256)0, 0); } \
    else               { v_i32_st_tnsr_sqz((COORD), (T_BLK), 6, z_i, SW_FLUSH, (bool256)0, 0); v_i32_st_tnsr_sqz((COORD), (T_MSK), 7, z_i, SW_FLUSH, (bool256)0, 0); } \
} while (0)

#define V8M_EMIT_VEC(PAIR_ID, V_IDX, KEEP_PRE_I32) do {                                               \
    const int64  _B  = v8m_b[(V_IDX)];                                                                \
    const uint64 _M  = v8m_m[(V_IDX)];                                                                \
    const bool64 _kp = v_i32_cmp_neq_b((KEEP_PRE_I32), z_i);                                          \
    const bool64 _tl = v_i32_cmp_less_b(_B, sent_bv) & v_i32_cmp_geq_b(_B, gmin_v);                   \
    const bool64 _em = _kp | _tl;                                                                     \
    const int64  _mp = v_i32_mov_vb(m1_i, 0, z_i, _em, 0);                                            \
    const bool256 _pr = v_i8_cmp_neq_b(*((const char256*)&_mp), z8);                                  \
    V8M_SQZ_ST((PAIR_ID), dst, union_blks, local_mask, _B, as_int64(_M), _pr);                        \
    u_tot_v = v_i32_add_vb(u_tot_v, one_i, 0, u_tot_v, _em, 0);                                       \
    u_lt_v  = v_i32_add_vb(u_lt_v,  one_i, 0, u_lt_v,  _kp, 0);                                       \
    const int64  _rb  = _B - gmin_v;                                                                  \
    const bool64 _i16 = _tl & v_i32_cmp_less_b(_rb, (int64)16);                                       \
    uint64 _tb = v_u32_mov_vb((uint64)1u << as_uint64(_rb), 0, z_u, _i16, 0);                         \
    V8M_OR_BCAST1(_tb, sh4, sh2, sh1);                                                                \
    tail_p_v |= _tb;                                                                                  \
} while (0)

void main(tensor h_ublks, tensor h_lmask, tensor h_ucnt, tensor pos,
          tensor union_blks, tensor local_mask, tensor valid_lim, tensor work_meta, tensor ucnt_out,
          int tok_off, int real_len, int n_vis_max, int M_sel, int cfg_pack) {
    cache_invalidate(SW_D);

    const int cid = get_index_space_offset()[1];
    if (cid >= 24) return;

    const int U_cap    = get_dim_size(union_blks, 0);
    const int n_groups = get_dim_size(union_blks, 1);
    const int B_grp    = (cfg_pack >> 4) & 15;
    const int K_blks   = (cfg_pack >> 8) & 0xffff;
    int m_budget       = (M_sel <= U_cap) ? M_sel : U_cap;
    if (m_budget < 64) m_budget = 64;
    const int n_wt     = (m_budget + K_blks - 1) / K_blks;
    const int n_pairs  = (n_groups + B_grp - 1) / B_grp;

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64  lane_i  = as_int64(lanes_u);
    const uint64 l8      = lanes_u & 7u;
    const uint64 l16     = lanes_u & 15u;
    const uint64 gbit    = l16 & 8u;

    const uint64 sh4_u   = V8M_SHF16_U32(gbit | (l8 ^ 4u));
    const uint64 sh2_u   = V8M_SHF16_U32(gbit | (l8 ^ 2u));
    const uint64 sh1_u   = V8M_SHF16_U32(gbit | (l8 ^ 1u));
    const uint64 shrev_u = V8M_SHF16_U32(gbit | (7u - l8));
    const uint64 sr1_u   = V8M_SHF16_U32(gbit | ((l8 - 1u) & 7u));
    const uint64 sl1_u   = V8M_SHF16_U32(gbit | ((l8 + 1u) & 7u));
    const uint64 bl0_u   = (uint64)0x80808080u;
    const uint64 bl15_u  = (uint64)0xa7a7a7a7u;

    const uchar256 sh4    = *((const uchar256*)&sh4_u);
    const uchar256 sh2    = *((const uchar256*)&sh2_u);
    const uchar256 sh1    = *((const uchar256*)&sh1_u);
    const uchar256 sh_rev = *((const uchar256*)&shrev_u);
    const uchar256 sh_r1  = *((const uchar256*)&sr1_u);
    const uchar256 sh_l1  = *((const uchar256*)&sl1_u);
    const uchar256 sh_l0  = *((const uchar256*)&bl0_u);
    const uchar256 sh_l15 = *((const uchar256*)&bl15_u);

    // 128-lane exclusive prefix sum maps for exact 256-lane equal-tie quota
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

    const bool64 up0 = v_u32_cmp_neq_b(lanes_u &  1u, 0u);
    const bool64 up1 = v_u32_cmp_neq_b(lanes_u &  2u, 0u);
    const bool64 up2 = v_u32_cmp_neq_b(lanes_u &  4u, 0u);
    const bool64 up3 = v_u32_cmp_neq_b(lanes_u &  8u, 0u);
    const bool64 up4 = v_u32_cmp_neq_b(lanes_u & 16u, 0u);
    const bool64 up5 = v_u32_cmp_neq_b(lanes_u & 32u, 0u);

    const bool64 pr1_g1  = v_u32_cmp_eq_b(l16, 8u);
    const bool64 pr1_dg  = v_u32_cmp_eq_b(l16, 0u);
    const bool64 pr1_lo  = v_u32_cmp_eq_b(lanes_u, 0u);
    const bool64 pl1_g0  = v_u32_cmp_eq_b(l16, 7u);
    const bool64 pl1_dg  = v_u32_cmp_eq_b(l16, 15u);
    const bool64 pl1_l63 = v_u32_cmp_eq_b(lanes_u, 63u);

    const int64     sent_bv = (int64)V8M_SENT_BLK;
    const int64     z_i     = (int64)0;
    const int64     one_i   = (int64)1;
    const int64     m1_i    = (int64)(-1);
    const uint64    z_u     = (uint64)0u;
    const uint64    mask16  = (uint64)0xffffu;
    const uint64    mask8hi = (uint64)0xff0000u;
    const uchar256  zu8     = (uchar256)0u;
    const char256   z8      = (char256)0;
    const ushort128 z16     = (ushort128)0u;
    const ushort128 c255_16 = (ushort128)255u;

    int sqz_pair = 0;

    #pragma clang loop unroll(disable)
    for (int wp = cid; wp < n_pairs; wp += 24) {
        int64 mt0 = z_i, mt1 = z_i;
        #pragma clang loop unroll(disable)
        for (int s_slot = 0; s_slot < B_grp; ++s_slot) {
            const int g = wp * B_grp + s_slot;
            if (g >= n_groups) {
                continue;
            }
            const int g0 = g << 1;
            const int g1 = g0 + 1;
            int u0 = s_i32_ld_g((__global__ int*)gen_addr((int5){g0, 0, 0, 0, 0}, h_ucnt));
            int u1 = s_i32_ld_g((__global__ int*)gen_addr((int5){g1, 0, 0, 0, 0}, h_ucnt));
            if (u0 < 0) u0 = 0;
            if (u1 < 0) u1 = 0;
            if (u0 > (V8M_MAX_VH << 6)) u0 = V8M_MAX_VH << 6;
            if (u1 > (V8M_MAX_VH << 6)) u1 = V8M_MAX_VH << 6;

            if (u0 == 0 && u1 == 0) {
                v_i32_st_tnsr_partial((int5){0, g, 0, 0, 0}, valid_lim, z_i, 31, 0);
                v_i32_st_tnsr_partial((int5){g, 0, 0, 0, 0}, ucnt_out, z_i, 0, 0);
                continue;
            }

            int g_min_nv = n_vis_max + 64;
            unsigned int ok_mask = 0u;
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 32; ++t) {
                const int q_loc = (g << 5) + t;
                int p = -1;
                if (q_loc < real_len) {
                    p = s_i32_ld_g((__global__ int*)gen_addr((int5){tok_off + q_loc, 0, 0, 0, 0}, pos));
                }
                if (p >= 0) {
                    const int nv = (p + 1) >> 2;
                    const int tc = (p + 1) & 3;
                    v8m_nvis[t] = nv;
                    v8m_tcnt[t] = tc;
                    ok_mask |= (1u << t);
                    if (tc > 0 && nv < g_min_nv) g_min_nv = nv;
                } else {
                    v8m_nvis[t] = -1;
                    v8m_tcnt[t] = 0;
                }
            }

            // Vh >= 2 guarantees Vtot >= 4 and Vtot % 4 == 0!
            const int umax = (u0 > u1) ? u0 : u1;
            int Vh = 2, k_log = 2;
            while ((Vh << 6) < umax) { Vh <<= 1; ++k_log; }
            const int Vtot = Vh << 1;

            // Load Half 0 ASC -> [0 .. Vh-1]: pack `(sc0 << 17) | m16_0` (bit 16 = 0)
            #pragma clang loop unroll(disable)
            for (int v = 0; v < Vh; ++v) {
                const int base = v << 6;
                if (base >= u0) {
                    v8m_b[v] = sent_bv;
                    v8m_m[v] = z_u;
                } else {
                    const int64  bv  = v_i32_ld_tnsr_b((int5){base, g0, 0, 0, 0}, h_ublks);
                    const uint64 raw = v_u32_ld_tnsr_b((int5){base, g0, 0, 0, 0}, h_lmask);
                    const uint64 mv  = ((raw & mask8hi) << 1) | (raw & mask16);
                    if (base + 64 <= u0) {
                        v8m_b[v] = bv;
                        v8m_m[v] = mv;
                    } else {
                        const bool64 ok = v_i32_cmp_less_b(lane_i, (int64)(u0 - base));
                        v8m_b[v] = v_i32_mov_vb(bv, 0, sent_bv, ok, 0);
                        v8m_m[v] = v_u32_mov_vb(mv, 0, z_u,     ok, 0);
                    }
                }
            }
            // Load Half 1 DESC (reversed!) -> [Vh .. 2*Vh-1]: pack `(sc1 << 17) | 0x10000 | m16_1` (bit 16 = 1)
            #pragma clang loop unroll(disable)
            for (int v = 0; v < Vh; ++v) {
                const int base = v << 6;
                const int dst_v = (Vtot - 1) - v;
                if (base >= u1) {
                    v8m_b[dst_v] = sent_bv;
                    v8m_m[dst_v] = z_u;
                } else {
                    int64  bv  = v_i32_ld_tnsr_b((int5){base, g1, 0, 0, 0}, h_ublks);
                    const uint64 raw = v_u32_ld_tnsr_b((int5){base, g1, 0, 0, 0}, h_lmask);
                    uint64 mv  = ((raw & mask8hi) << 1) | (uint64)0x10000u | (raw & mask16);
                    if (base + 64 > u1) {
                        const bool64 ok = v_i32_cmp_less_b(lane_i, (int64)(u1 - base));
                        bv = v_i32_mov_vb(bv, 0, sent_bv, ok, 0);
                        mv = v_u32_mov_vb(mv, 0, z_u,     ok, 0);
                    }
                    v8m_b[dst_v] = v8m_rev64_i(bv, sh_rev);
                    v8m_m[dst_v] = v8m_rev64_u(mv, sh_rev);
                }
            }

            // Single Bitonic Merge (ALL ASCENDING!)
            #pragma clang loop unroll(disable)
            for (int st = k_log - 1; st >= 0; --st) {
                const int stride = 1 << st;
                const int span   = stride << 1;
                if (stride >= 2) {
                    #pragma clang loop unroll(disable)
                    for (int base = 0; base < Vtot; base += span) {
                        #pragma clang loop unroll(disable)
                        for (int j = 0; j < stride; j += 2) {
                            const int ia0 = base + j,     ib0 = ia0 + stride;
                            const int ia1 = base + j + 1, ib1 = ia1 + stride;
                            const int64  ba0 = v8m_b[ia0], bb0 = v8m_b[ib0];
                            const uint64 ma0 = v8m_m[ia0], mb0 = v8m_m[ib0];
                            const int64  ba1 = v8m_b[ia1], bb1 = v8m_b[ib1];
                            const uint64 ma1 = v8m_m[ia1], mb1 = v8m_m[ib1];
                            const bool64 sw0 = v_i32_cmp_grt_b(ba0, bb0);
                            const bool64 sw1 = v_i32_cmp_grt_b(ba1, bb1);
                            v8m_b[ia0] = v_i32_mov_vb(bb0, 0, ba0, sw0, 0);
                            v8m_b[ib0] = v_i32_mov_vb(ba0, 0, bb0, sw0, 0);
                            v8m_m[ia0] = v_u32_mov_vb(mb0, 0, ma0, sw0, 0);
                            v8m_m[ib0] = v_u32_mov_vb(ma0, 0, mb0, sw0, 0);
                            v8m_b[ia1] = v_i32_mov_vb(bb1, 0, ba1, sw1, 0);
                            v8m_b[ib1] = v_i32_mov_vb(ba1, 0, bb1, sw1, 0);
                            v8m_m[ia1] = v_u32_mov_vb(mb1, 0, ma1, sw1, 0);
                            v8m_m[ib1] = v_u32_mov_vb(ma1, 0, mb1, sw1, 0);
                        }
                    }
                } else {
                    #pragma clang loop unroll(disable)
                    for (int base = 0; base < Vtot; base += 2) {
                        const int64  ba0 = v8m_b[base],     bb0 = v8m_b[base + 1];
                        const uint64 ma0 = v8m_m[base],     mb0 = v8m_m[base + 1];
                        const bool64 sw0 = v_i32_cmp_grt_b(ba0, bb0);
                        v8m_b[base]     = v_i32_mov_vb(bb0, 0, ba0, sw0, 0);
                        v8m_b[base + 1] = v_i32_mov_vb(ba0, 0, bb0, sw0, 0);
                        v8m_m[base]     = v_u32_mov_vb(mb0, 0, ma0, sw0, 0);
                        v8m_m[base + 1] = v_u32_mov_vb(ma0, 0, mb0, sw0, 0);
                    }
                }
            }
            #pragma clang loop unroll(disable)
            for (int v = 0; v < Vtot; v += 2) {
                int64  b0 = v8m_b[v], b1 = v8m_b[v + 1];
                uint64 m0 = v8m_m[v], m1 = v8m_m[v + 1];
                V8M_CE2_DG (b0, m0, b1, m1, 2, 3, 0, 1, up5);
                V8M_CE2_DG (b0, m0, b1, m1, 1, 0, 3, 2, up4);
                V8M_CE2_GRP(b0, m0, b1, m1,             up3);
                V8M_CE2_SHF(b0, m0, b1, m1, sh4,        up2);
                V8M_CE2_SHF(b0, m0, b1, m1, sh2,        up1);
                V8M_CE2_SHF(b0, m0, b1, m1, sh1,        up0);
                v8m_b[v] = b0; v8m_b[v + 1] = b1;
                v8m_m[v] = m0; v8m_m[v + 1] = m1;
            }

            // Pass A: Pure-VPU Adjacent-Dedup IN-PLACE + Pack 4x64 u8 Scores into `v8m_sc[Vtot/4]`!
            int64  prev_blk = sent_bv;
            uint64 prev_m32 = z_u;
            uint64 prev_sc  = z_u;
            int64  u_pre_v  = z_i;
            int64  u_tl_v   = z_i;
            const int64 gmin_v = (int64)g_min_nv;
            const int n_sc_vec = Vtot >> 2;

            #pragma clang loop unroll(disable)
            for (int q = 0; q < n_sc_vec; ++q) {
                uint64 pk_sc = z_u;
                #pragma clang loop unroll(disable)
                for (int sub = 0; sub < 4; ++sub) {
                    const int v = (q << 2) + sub;
                    const int64  B  = v8m_b[v];
                    const uint64 P  = v8m_m[v];
                    const uint64 m16  = P & mask16;
                    const bool64 is_h1 = v_u32_cmp_neq_b(P & (uint64)0x10000u, 0u);
                    uint64 M32 = v_u32_mov_vb(m16 << 16, 0, m16, is_h1, 0);
                    uint64 SC  = (P >> 17) & (uint64)255u;

                    const int64  b_p = v8m_shr1(B,              sh_r1, pr1_g1, pr1_dg, pr1_lo, prev_blk);
                    const uint64 m_p = as_uint64(v8m_shr1(as_int64(M32), sh_r1, pr1_g1, pr1_dg, pr1_lo, as_int64(prev_m32)));
                    const uint64 s_p = as_uint64(v8m_shr1(as_int64(SC),  sh_r1, pr1_g1, pr1_dg, pr1_lo, as_int64(prev_sc)));
                    const bool64 dup_p = v_i32_cmp_eq_b(B, b_p);
                    M32 = v_u32_or_vb(M32, m_p, 0, M32, dup_p, 0);
                    SC  = v_u32_mov_vb(v_u32_max_b(SC, s_p), 0, SC, dup_p, 0);

                    const int64 next0 = (v + 1 < Vtot) ? v8m_bcast_l0(v8m_b[v + 1], sh_l0) : sent_bv;
                    const int64 B_nxt = v8m_shl1(B, sh_l1, pl1_g0, pl1_dg, pl1_l63, next0);

                    prev_blk = v8m_bcast_l63(B, sh_l15);
                    prev_m32 = as_uint64(v8m_bcast_l63(as_int64(M32), sh_l15));
                    prev_sc  = as_uint64(v8m_bcast_l63(as_int64(SC),  sh_l15));

                    const bool64 is_uniq = v_i32_cmp_less_b(B, sent_bv) & v_i32_cmp_neq_b(B, B_nxt);
                    const bool64 is_pre  = is_uniq & v_i32_cmp_less_b(B, gmin_v);
                    const bool64 is_tl   = is_uniq & v_i32_cmp_geq_b(B, gmin_v);

                    // Overwrite non-unique lanes with sent_bv in-place so Pass C needs ZERO shl1!
                    v8m_b[v] = v_i32_mov_vb(B, 0, sent_bv, is_uniq, 0);
                    v8m_m[v] = M32;

                    const uint64 sc_eff = v_u32_mov_vb(v_u32_max_b(SC, (uint64)1u), 0, z_u, is_pre, 0);
                    pk_sc |= (sc_eff << (sub << 3));

                    u_pre_v = v_i32_add_vb(u_pre_v, one_i, 0, u_pre_v, is_pre, 0);
                    u_tl_v  = v_i32_add_vb(u_tl_v,  one_i, 0, u_tl_v,  is_tl,  0);
                }
                v8m_sc[q] = *((const uchar256*)&pk_sc);
            }

            V8M_SUM_BCAST1(u_pre_v, sh4, sh2, sh1);
            V8M_SUM_BCAST1(u_tl_v,  sh4, sh2, sh1);
            const int64 tgt_pre_v = v_i32_max_b((int64)m_budget - u_tl_v, (int64)1);

            // Pass B: Exact 8-Bit `uchar256` Binary Search + 256-Lane Tie Quota (0.06 us in VLM!)
            uint64 th_u  = (uint64)0u;
            int64 hi_cnt = z_i;
            #pragma clang loop unroll(disable)
            for (int bit = 7; bit >= 0; --bit) {
                const uint64 mid_32  = th_u | ((uint64)1u << bit);
                const uint64 mid_rep = mid_32 * (uint64)0x01010101u;
                const uchar256 mid8  = *((const uchar256*)&mid_rep);

                uchar256 c0 = zu8, c1 = zu8;
                int q = 0;
                #pragma clang loop unroll(disable)
                for (; q + 1 < n_sc_vec; q += 2) {
                    c0 = v_u8_add_vb(c0, (unsigned char)1u, 0, c0, v_u8_cmp_geq_b(v8m_sc[q + 0], mid8), 0);
                    c1 = v_u8_add_vb(c1, (unsigned char)1u, 0, c1, v_u8_cmp_geq_b(v8m_sc[q + 1], mid8), 0);
                }
                if (q < n_sc_vec) {
                    c0 = v_u8_add_vb(c0, (unsigned char)1u, 0, c0, v_u8_cmp_geq_b(v8m_sc[q], mid8), 0);
                }
                const int256 rw = convert_uchar256_to_int256(c0 + c1, 0);
                int64 cnt = (rw.v1 + rw.v2) + (rw.v3 + rw.v4);
                V8M_SUM_BCAST1(cnt, sh4, sh2, sh1);

                const bool64 ge = v_i32_cmp_geq_b(cnt, tgt_pre_v);
                th_u   = v_u32_mov_vb(mid_32, 0, th_u,   ge, 0);
                hi_cnt = v_i32_mov_vb(cnt,    0, hi_cnt, ge, 1);
            }
            // If u_pre_v <= tgt_pre_v, th_u == 0 -> clamp th_u to 1 and hi_cnt to 0 so ALL pre-tail blocks (sc >= 1) emit!
            const bool64 need_prune = v_i32_cmp_grt_b(u_pre_v, tgt_pre_v);
            th_u   = v_u32_mov_vb(v_u32_max_b(th_u, (uint64)1u), 0, (uint64)1u, need_prune, 0);
            hi_cnt = v_i32_mov_vb(hi_cnt,                        0, z_i,        need_prune, 0);

            const uint64 th_rep = th_u * (uint64)0x01010101u;
            const uchar256 th8  = *((const uchar256*)&th_rep);

            const uint64 rem_eq_u = (uint64)v_i32_max_b(tgt_pre_v - hi_cnt, z_i);
            const uint64 rem_eq_d = rem_eq_u | (rem_eq_u << 16);
            const ushort128 rem_eq_v = *((const ushort128*)&rem_eq_d);
            uchar256 eq0 = zu8, eq1 = zu8;
            int qe = 0;
            #pragma clang loop unroll(disable)
            for (; qe + 1 < n_sc_vec; qe += 2) {
                eq0 = v_u8_add_vb(eq0, (unsigned char)1u, 0, eq0, v_u8_cmp_eq_b(v8m_sc[qe + 0], th8), 0);
                eq1 = v_u8_add_vb(eq1, (unsigned char)1u, 0, eq1, v_u8_cmp_eq_b(v8m_sc[qe + 1], th8), 0);
            }
            if (qe < n_sc_vec) {
                eq0 = v_u8_add_vb(eq0, (unsigned char)1u, 0, eq0, v_u8_cmp_eq_b(v8m_sc[qe], th8), 0);
            }
            const ushort256 eq16 = convert_uchar256_to_ushort256(eq0 + eq1, SW_LINEAR);
            ushort128 ps_lo, tot_lo, ps_hi, tot_hi;
            V8M_PREFIX128(eq16.v1, ps_lo, tot_lo);
            V8M_PREFIX128(eq16.v2, ps_hi, tot_hi);
            ps_hi += tot_lo;
            const ushort128 q_lo = v_u16_min_b(v_u16_sel_grt_u16_b(rem_eq_v, ps_lo, rem_eq_v - ps_lo, z16), c255_16);
            const ushort128 q_hi = v_u16_min_b(v_u16_sel_grt_u16_b(rem_eq_v, ps_hi, rem_eq_v - ps_hi, z16), c255_16);
            const uchar256 quota8 = convert_ushort256_to_uchar256((ushort256){q_lo, q_hi}, SW_LINEAR);
            uchar256 seen8 = zu8;

            // Pass C: 100% Pure-VPU Hardware Squeeze-Store (strictly ascending union_blks + exact local_mask + valid_lim!)
            const int pair_id = sqz_pair++ & 3;
            const int5 dst    = (int5){0, g, 0, 0, 0};
            V8M_SQZ_RESET(pair_id);

            int64  u_tot_v  = z_i;
            int64  u_lt_v   = z_i;
            uint64 tail_p_v = z_u;

            #pragma clang loop unroll(disable)
            for (int q = 0; q < n_sc_vec; ++q) {
                const uchar256 u = v8m_sc[q];
                const bool256 igt = v_u8_cmp_grt_b(u, th8);
                const bool256 ieq = v_u8_cmp_eq_b(u, th8);
                const bool256 tk  = v_u8_cmp_less_vb(seen8, quota8, 0, igt, ieq, 0);
                seen8 = v_u8_add_vb(seen8, (unsigned char)1u, 0, seen8, ieq, 0);
                const char256 m8  = v_i8_mov_vb((char256)-1, 0, z8, tk, 0);
                const int256  m32 = convert_char256_to_int256(m8, 0);

                const int v0 = q << 2;
                V8M_EMIT_VEC(pair_id, v0 + 0, m32.v1);
                V8M_EMIT_VEC(pair_id, v0 + 1, m32.v2);
                V8M_EMIT_VEC(pair_id, v0 + 2, m32.v3);
                V8M_EMIT_VEC(pair_id, v0 + 3, m32.v4);
            }
            V8M_SQZ_FLUSH(pair_id, dst, union_blks, local_mask);

            int64 u_sum = u_tot_v;
            V8M_SUM_BCAST1(u_sum, sh4, sh2, sh1);
            const int64 u_cl = v_i32_min_b(u_sum, (int64)U_cap);
            v_i32_st_tnsr_partial((int5){g, 0, 0, 0, 0}, ucnt_out, u_cl, 0, 0);

            // Compute exact `valid_lim[0..31]` purely in VPU!
            const uint64 bit_sel = (uint64)1u << (lanes_u & 31u);
            const bool64 tail_ok = v_u32_cmp_neq_b(tail_p_v & bit_sel, 0u) & v_i32_cmp_less_b(lane_i, (int64)16);
            int64 vlim_v = m1_i;
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 32; ++t) {
                const int tc = v8m_tcnt[t];
                if (tc > 0) {
                    const int rel = v8m_nvis[t] - g_min_nv;
                    const bool64 bel = tail_ok & v_i32_cmp_less_b(lane_i, (int64)rel);
                    int64 tot = v_i32_add_vb(u_lt_v, one_i, 0, u_lt_v, bel, 0);
                    V8M_SUM_BCAST1(tot, sh4, sh2, sh1);
                    vlim_v = v_i32_sel_eq_i32_b(lane_i, (int64)t, (tot << 2) + (int64)tc, vlim_v);
                }
            }
            const int64 full_toks_v = u_cl << 2;
            const bool64 ok_v = v_u32_cmp_neq_b(((uint64)ok_mask) & bit_sel, 0u);
            int64 vlim_out = v_i32_sel_geq_i32_b(vlim_v, z_i, vlim_v, full_toks_v);
            vlim_out = v_i32_mov_vb(vlim_out, 0, z_i, ok_v, 0);
            v_i32_st_tnsr_partial((int5){0, g, 0, 0, 0}, valid_lim, vlim_out, 31, 0);

            if (s_slot == 0) mt0 = u_cl;
            else             mt1 = u_cl;
        }

        // Step 5: Write full wave row work_meta[0 .. 4*B_grp-1, w_base+kt] purely in VPU (ZERO scalar readbacks!)
        const int w_base = wp * n_wt;
        #pragma clang loop unroll(disable)
        for (int kt = 0; kt < n_wt; ++kt) {
            const int b_start = kt * K_blks;
            const int fl = (kt == 0 ? 1 : 0) | (kt + 1 == n_wt ? 2 : 0) | (kt == 1 ? 4 : 0);
            const int g0_s = (wp * B_grp + 0 < n_groups) ? (wp * B_grp + 0) : 0;
            const int g1_s = (wp * B_grp + 1 < n_groups) ? (wp * B_grp + 1) : 0;
            const int64 bc0 = v_i32_min_b(v_i32_max_b(mt0 - (int64)b_start, z_i), (int64)K_blks);
            const int64 bc1 = v_i32_min_b(v_i32_max_b(mt1 - (int64)b_start, z_i), (int64)K_blks);
            int64 wv = (int64)g0_s;
            wv = v_i32_sel_eq_i32_b(lane_i, (int64)1, (int64)b_start, wv);
            wv = v_i32_sel_eq_i32_b(lane_i, (int64)2, bc0,            wv);
            wv = v_i32_sel_eq_i32_b(lane_i, (int64)3, (int64)fl,      wv);
            if (B_grp > 1) {
                wv = v_i32_sel_eq_i32_b(lane_i, (int64)4, (int64)g1_s,    wv);
                wv = v_i32_sel_eq_i32_b(lane_i, (int64)5, (int64)b_start, wv);
                wv = v_i32_sel_eq_i32_b(lane_i, (int64)6, bc1,            wv);
                wv = v_i32_sel_eq_i32_b(lane_i, (int64)7, (int64)fl,      wv);
            }
            v_i32_st_tnsr_partial((int5){0, w_base + kt, 0, 0, 0}, work_meta, wv, (B_grp << 2) - 1, 0);
        }
    }
}
