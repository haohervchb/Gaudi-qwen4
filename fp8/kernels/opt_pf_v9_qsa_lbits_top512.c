// SPDX-License-Identifier: Apache-2.0
// Prefill v9/v10 Direct-SCAL Gaudi2 TPC-C Kernel:
//   100%-VRF Exact 12-Bit Radix-4 Per-Query Top-512 `local_bits` Mask Builder
//   (`opt_pf_v9_qsa_lbits_top512.o` — V10 upgrade:
//    - Hardware MME `reluEn=1` (`G_cfg >> 16`) removes 16x `max.f8_143`/query!
//    - `ushort128 lo_u` kept directly in u16 + separated `_t0/_t1/_t2` in `V9LB_SUM_BCAST3`!
//    - Removes `if (has_8)` branch inside Radix/ACCEQ (sv6=sv7=0 never match >=1)!
//    - 4-accumulator `V9LB_ACCEQ` + 4-way lockstep `V9LB_PACK_QUAD` (eliminates pack NOPs!)
//    - Hoisted `prefix128` constants outside `for(r)`!)
//
// Tensors (3, dim 0 fastest):
//   0 fsc_f8     F8  [M_sel, 4, G * B_f]    (SRAM! M_sel in {768, 1024})
//   1 valid_lim  I32 [G, N_tiles]           (SRAM top!)
//   2 local_bits I32 [U_words, G, N_tiles]  (SRAM top! U_words = M_sel / 32 in {24, 32})
// SRFs (2): S0 int g0, S1 int G_cfg (bits[15:0]=G in {32,64,128}; bit 16=pre_relu [MME reluEn=1]).
// Grid: dim 1 = r in [0 .. G * B_f) -> add_tpc(..., G * B_f, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

#define V9LB_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                      \
    as_ushort128(v_u32_mov_dual_group_all_b(                                                         \
        as_uint64(X), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), as_uint64(INC)))
#define V9LB_SHUF_U16(X, MAP)                                                                        \
    as_ushort128(v_u8_shuffle_b(as_uchar256(X), (MAP), 0, z8))

#define V9LB_SUM_BCAST1(V, SH4, SH2, SH1) do {                                                       \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V));                 \
    (V) += v_i32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V));                 \
    (V) += v_i32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, (V));                                    \
    (V) += v_i32_shuffle_b((V), (SH4), 0, z_i);                                                      \
    (V) += v_i32_shuffle_b((V), (SH2), 0, z_i);                                                      \
    (V) += v_i32_shuffle_b((V), (SH1), 0, z_i);                                                      \
} while (0)

#define V9LB_SUM_BCAST4(V0, V1, V2, V3, SH4, SH2, SH1) do {                                          \
    int64 _t0, _t1, _t2, _t3;                                                                        \
    _t0 = v_i32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                \
    _t1 = v_i32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));                \
    _t2 = v_i32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));                \
    _t3 = v_i32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));                \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                              \
    _t0 = v_i32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                \
    _t1 = v_i32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));                \
    _t2 = v_i32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));                \
    _t3 = v_i32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));                \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                              \
    _t0 = v_i32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                   \
    _t1 = v_i32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                   \
    _t2 = v_i32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                   \
    _t3 = v_i32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                   \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                              \
    _t0 = v_i32_shuffle_b((V0), (SH4), 0, z_i); _t1 = v_i32_shuffle_b((V1), (SH4), 0, z_i);          \
    _t2 = v_i32_shuffle_b((V2), (SH4), 0, z_i); _t3 = v_i32_shuffle_b((V3), (SH4), 0, z_i);          \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                              \
    _t0 = v_i32_shuffle_b((V0), (SH2), 0, z_i); _t1 = v_i32_shuffle_b((V1), (SH2), 0, z_i);          \
    _t2 = v_i32_shuffle_b((V2), (SH2), 0, z_i); _t3 = v_i32_shuffle_b((V3), (SH2), 0, z_i);          \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                              \
    _t0 = v_i32_shuffle_b((V0), (SH1), 0, z_i); _t1 = v_i32_shuffle_b((V1), (SH1), 0, z_i);          \
    _t2 = v_i32_shuffle_b((V2), (SH1), 0, z_i); _t3 = v_i32_shuffle_b((V3), (SH1), 0, z_i);          \
    (V0) += _t0; (V1) += _t1; (V2) += _t2; (V3) += _t3;                                              \
} while (0)

static inline ushort128 v9lb_bcast_i32_to_u16(int64 v) {
    const uint64 u = as_uint64(v) & (uint64)0xFFFFu;
    return as_ushort128(u | (u << 16));
}

#define V9LB_LOAD_256(C0, ULO, UHI) do {                                                                 \
    minifloat256 _f0 = v_f8_ld_tnsr_b((int5){(C0), 0, r, 0, 0}, fsc_f8);                                 \
    minifloat256 _f1 = v_f8_ld_tnsr_b((int5){(C0), 1, r, 0, 0}, fsc_f8);                                 \
    minifloat256 _f2 = v_f8_ld_tnsr_b((int5){(C0), 2, r, 0, 0}, fsc_f8);                                 \
    minifloat256 _f3 = v_f8_ld_tnsr_b((int5){(C0), 3, r, 0, 0}, fsc_f8);                                 \
    if (!pre_relu) {                                                                                     \
        _f0 = v_f8_max_b(_f0, zf8); _f1 = v_f8_max_b(_f1, zf8);                                          \
        _f2 = v_f8_max_b(_f2, zf8); _f3 = v_f8_max_b(_f3, zf8);                                          \
    }                                                                                                    \
    const bfloat256 _b0 = convert_minifloat256_to_bfloat256(_f0, SW_LINEAR);                             \
    const bfloat256 _b1 = convert_minifloat256_to_bfloat256(_f1, SW_LINEAR);                             \
    const bfloat256 _b2 = convert_minifloat256_to_bfloat256(_f2, SW_LINEAR);                             \
    const bfloat256 _b3 = convert_minifloat256_to_bfloat256(_f3, SW_LINEAR);                             \
    const ushort128 _sl0 = as_ushort128((_b0.v1 + _b1.v1) + (_b2.v1 + _b3.v1));                          \
    const ushort128 _sh0 = as_ushort128((_b0.v2 + _b1.v2) + (_b2.v2 + _b3.v2));                          \
    const ushort128 _sl1 = v_u16_max_b(_sl0, (ushort128)0x3AFFu);                                        \
    const ushort128 _sh1 = v_u16_max_b(_sh0, (ushort128)0x3AFFu);                                        \
    const ushort128 _sl2 = v_u16_min_b(_sl1, (ushort128)0x450Eu);                                        \
    const ushort128 _sh2 = v_u16_min_b(_sh1, (ushort128)0x450Eu);                                        \
    ushort128 _ul = _sl2 - (ushort128)0x3AFEu;                                                           \
    ushort128 _uh = _sh2 - (ushort128)0x3AFEu;                                                           \
    const int _rem = n_comp - (C0);                                                                      \
    if (_rem <= 0) { _ul = z16; _uh = z16; }                                                             \
    else if (_rem < 128) {                                                                               \
        _ul = v_u16_mov_vb(_ul, 0, z16, v_u16_cmp_less_b(lane_u16, (unsigned short)_rem), 0);            \
        _uh = z16;                                                                                       \
    } else if (_rem < 256) {                                                                             \
        _uh = v_u16_mov_vb(_uh, 0, z16, v_u16_cmp_less_b(lane_u16, (unsigned short)(_rem - 128)), 0);    \
    }                                                                                                    \
    (ULO) = _ul; (UHI) = _uh;                                                                            \
} while (0)

#define V9LB_ACC4(XV) do {                                                                               \
    c1 = v_u16_add_vb(c1, (unsigned short)1u, 0, c1, v_u16_cmp_geq_b((XV), f1), 0);                      \
    c2 = v_u16_add_vb(c2, (unsigned short)1u, 0, c2, v_u16_cmp_geq_b((XV), f2), 0);                      \
    c3 = v_u16_add_vb(c3, (unsigned short)1u, 0, c3, v_u16_cmp_geq_b((XV), f3), 0);                      \
    c4 = v_u16_add_vb(c4, (unsigned short)1u, 0, c4, v_u16_cmp_geq_b((XV), f4), 0);                      \
} while (0)

// 4-vector lockstep bit-pack: 4-way interleaved or16_per_dg + dual_group -> ZERO reduction NOPs!
#define V9LB_PACK_QUAD(XA, XB, XC, XD, W0) do {                                                          \
    const bool128 _igta = v_u16_cmp_grt_b((XA), thr_v);                                                  \
    const bool128 _ieqa = v_u16_cmp_eq_b((XA), thr_v);                                                   \
    const bool128 _igtb = v_u16_cmp_grt_b((XB), thr_v);                                                  \
    const bool128 _ieqb = v_u16_cmp_eq_b((XB), thr_v);                                                   \
    const bool128 _igtc = v_u16_cmp_grt_b((XC), thr_v);                                                  \
    const bool128 _ieqc = v_u16_cmp_eq_b((XC), thr_v);                                                   \
    const bool128 _igtd = v_u16_cmp_grt_b((XD), thr_v);                                                  \
    const bool128 _ieqd = v_u16_cmp_eq_b((XD), thr_v);                                                   \
    const bool128 _tka  = v_u16_cmp_less_vb(seen16, quota16, 0, _igta, _ieqa, 0);                        \
    seen16 = v_u16_add_vb(seen16, (unsigned short)1u, 0, seen16, _ieqa, 0);                              \
    const uint64 _ua = as_uint64(v_u16_mov_vb((ushort128)1u, 0, z16, _tka, 0));                          \
    const bool128 _tkb  = v_u16_cmp_less_vb(seen16, quota16, 0, _igtb, _ieqb, 0);                        \
    seen16 = v_u16_add_vb(seen16, (unsigned short)1u, 0, seen16, _ieqb, 0);                              \
    const uint64 _ub = as_uint64(v_u16_mov_vb((ushort128)1u, 0, z16, _tkb, 0));                          \
    const bool128 _tkc  = v_u16_cmp_less_vb(seen16, quota16, 0, _igtc, _ieqc, 0);                        \
    seen16 = v_u16_add_vb(seen16, (unsigned short)1u, 0, seen16, _ieqc, 0);                              \
    const uint64 _uc = as_uint64(v_u16_mov_vb((ushort128)1u, 0, z16, _tkc, 0));                          \
    const bool128 _tkd  = v_u16_cmp_less_vb(seen16, quota16, 0, _igtd, _ieqd, 0);                        \
    seen16 = v_u16_add_vb(seen16, (unsigned short)1u, 0, seen16, _ieqd, 0);                              \
    const uint64 _ud = as_uint64(v_u16_mov_vb((ushort128)1u, 0, z16, _tkd, 0));                          \
    uint64 _ma = v_u32_sel_eq_u32_b(_ua & (uint64)0xFFFFu, z_u, z_u, bit_lo)                             \
               | v_u32_sel_eq_u32_b(_ua >> 16,             z_u, z_u, bit_hi);                            \
    uint64 _mb = v_u32_sel_eq_u32_b(_ub & (uint64)0xFFFFu, z_u, z_u, bit_lo)                             \
               | v_u32_sel_eq_u32_b(_ub >> 16,             z_u, z_u, bit_hi);                            \
    uint64 _mc = v_u32_sel_eq_u32_b(_uc & (uint64)0xFFFFu, z_u, z_u, bit_lo)                             \
               | v_u32_sel_eq_u32_b(_uc >> 16,             z_u, z_u, bit_hi);                            \
    uint64 _md = v_u32_sel_eq_u32_b(_ud & (uint64)0xFFFFu, z_u, z_u, bit_lo)                             \
               | v_u32_sel_eq_u32_b(_ud >> 16,             z_u, z_u, bit_hi);                            \
    uint64 _ta, _tb, _tc, _td;                                                                           \
    _ta = v_u32_mov_group_b(_ma, DM_ALL_MASK, DM_SWAP_GRP, _ma);                                         \
    _tb = v_u32_mov_group_b(_mb, DM_ALL_MASK, DM_SWAP_GRP, _mb);                                         \
    _tc = v_u32_mov_group_b(_mc, DM_ALL_MASK, DM_SWAP_GRP, _mc);                                         \
    _td = v_u32_mov_group_b(_md, DM_ALL_MASK, DM_SWAP_GRP, _md);                                         \
    _ma |= _ta; _mb |= _tb; _mc |= _tc; _md |= _td;                                                      \
    _ta = v_u32_shuffle_b(_ma, sh4, 0, z_u); _tb = v_u32_shuffle_b(_mb, sh4, 0, z_u);                    \
    _tc = v_u32_shuffle_b(_mc, sh4, 0, z_u); _td = v_u32_shuffle_b(_md, sh4, 0, z_u);                    \
    _ma |= _ta; _mb |= _tb; _mc |= _tc; _md |= _td;                                                      \
    _ta = v_u32_shuffle_b(_ma, sh2, 0, z_u); _tb = v_u32_shuffle_b(_mb, sh2, 0, z_u);                    \
    _tc = v_u32_shuffle_b(_mc, sh2, 0, z_u); _td = v_u32_shuffle_b(_md, sh2, 0, z_u);                    \
    _ma |= _ta; _mb |= _tb; _mc |= _tc; _md |= _td;                                                      \
    _ta = v_u32_shuffle_b(_ma, sh1, 0, z_u); _tb = v_u32_shuffle_b(_mb, sh1, 0, z_u);                    \
    _tc = v_u32_shuffle_b(_mc, sh1, 0, z_u); _td = v_u32_shuffle_b(_md, sh1, 0, z_u);                    \
    _ma |= _ta; _mb |= _tb; _mc |= _tc; _md |= _td;                                                      \
    _ta = v_u32_mov_dual_group_all_b(_ma, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, _ma);                      \
    _tb = v_u32_mov_dual_group_all_b(_mb, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, _mb);                      \
    _tc = v_u32_mov_dual_group_all_b(_mc, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, _mc);                      \
    _td = v_u32_mov_dual_group_all_b(_md, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, _md);                      \
    out_bits = v_u32_sel_eq_u32_b(lanes_u, (uint64)((W0) +  0), _ta, out_bits);                          \
    out_bits = v_u32_sel_eq_u32_b(lanes_u, (uint64)((W0) +  4), _tb, out_bits);                          \
    out_bits = v_u32_sel_eq_u32_b(lanes_u, (uint64)((W0) +  8), _tc, out_bits);                          \
    out_bits = v_u32_sel_eq_u32_b(lanes_u, (uint64)((W0) + 12), _td, out_bits);                          \
    _ta = v_u32_mov_dual_group_all_b(_ma, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, _ma);                      \
    _tb = v_u32_mov_dual_group_all_b(_mb, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, _mb);                      \
    _tc = v_u32_mov_dual_group_all_b(_mc, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, _mc);                      \
    _td = v_u32_mov_dual_group_all_b(_md, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, _md);                      \
    out_bits = v_u32_sel_eq_u32_b(lanes_u, (uint64)((W0) +  1), _ta, out_bits);                          \
    out_bits = v_u32_sel_eq_u32_b(lanes_u, (uint64)((W0) +  5), _tb, out_bits);                          \
    out_bits = v_u32_sel_eq_u32_b(lanes_u, (uint64)((W0) +  9), _tc, out_bits);                          \
    out_bits = v_u32_sel_eq_u32_b(lanes_u, (uint64)((W0) + 13), _td, out_bits);                          \
    _ta = v_u32_mov_dual_group_all_b(_ma, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, _ma);                      \
    _tb = v_u32_mov_dual_group_all_b(_mb, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, _mb);                      \
    _tc = v_u32_mov_dual_group_all_b(_mc, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, _mc);                      \
    _td = v_u32_mov_dual_group_all_b(_md, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, _md);                      \
    out_bits = v_u32_sel_eq_u32_b(lanes_u, (uint64)((W0) +  2), _ta, out_bits);                          \
    out_bits = v_u32_sel_eq_u32_b(lanes_u, (uint64)((W0) +  6), _tb, out_bits);                          \
    out_bits = v_u32_sel_eq_u32_b(lanes_u, (uint64)((W0) + 10), _tc, out_bits);                          \
    out_bits = v_u32_sel_eq_u32_b(lanes_u, (uint64)((W0) + 14), _td, out_bits);                          \
    _ta = v_u32_mov_dual_group_all_b(_ma, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, _ma);                      \
    _tb = v_u32_mov_dual_group_all_b(_mb, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, _mb);                      \
    _tc = v_u32_mov_dual_group_all_b(_mc, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, _mc);                      \
    _td = v_u32_mov_dual_group_all_b(_md, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, _md);                      \
    out_bits = v_u32_sel_eq_u32_b(lanes_u, (uint64)((W0) +  3), _ta, out_bits);                          \
    out_bits = v_u32_sel_eq_u32_b(lanes_u, (uint64)((W0) +  7), _tb, out_bits);                          \
    out_bits = v_u32_sel_eq_u32_b(lanes_u, (uint64)((W0) + 11), _tc, out_bits);                          \
    out_bits = v_u32_sel_eq_u32_b(lanes_u, (uint64)((W0) + 15), _td, out_bits);                          \
} while (0)

void main(tensor fsc_f8, tensor valid_lim, tensor local_bits, int g0, int G_cfg) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int G        = G_cfg & 0xFFFF;
    const int pre_relu = (G_cfg >> 16) & 1;
    const int M_sel    = get_dim_size(fsc_f8, 0);      // 768 or 1024
    const int U_words  = get_dim_size(local_bits, 0);  // 24 or 32
    const int n_tiles  = get_dim_size(local_bits, 2);
    const int g_shift  = (G == 32) ? 5 : ((G == 64) ? 6 : 7);
    const int g_mask   = G - 1;
    const int has_8    = (M_sel > 768);

    const uint64 lanes_u    = read_lane_id_4b_b();
    const int64  lane_i     = as_int64(lanes_u);
    const uint64 l8         = lanes_u & 7u;
    const uint64 sh4_u      = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 sh2_u      = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 sh1_u      = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4      = *((const uchar256*)&sh4_u);
    const uchar256 sh2      = *((const uchar256*)&sh2_u);
    const uchar256 sh1      = *((const uchar256*)&sh1_u);

    const uint64 l16        = lanes_u & 15u;
    const uint64 bit_lo     = (uint64)1u << (l16 << 1);
    const uint64 bit_hi     = bit_lo << 1;

    const uchar256  lane_1b    = read_lane_id_1b_b();
    const ushort128 lane_u16   = read_lane_id_2b_b();
    const uchar256  grp_b      = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
    const ushort128 lane16_u16 = lane_u16 & (unsigned short)15u;
    const bool128   is_g0      = v_u16_cmp_eq_b(lane_u16 & (unsigned short)16u, (unsigned short)0u);
    const bool128   ge1        = v_u16_cmp_geq_b(lane16_u16, (unsigned short)1u);
    const bool128   ge2        = v_u16_cmp_geq_b(lane16_u16, (unsigned short)2u);
    const bool128   ge4        = v_u16_cmp_geq_b(lane16_u16, (unsigned short)4u);
    const bool128   ge8        = v_u16_cmp_geq_b(lane16_u16, (unsigned short)8u);
    const uchar256  sr2        = grp_b | ((lane_1b - (unsigned char)2u)  & (unsigned char)31u);
    const uchar256  sr4        = grp_b | ((lane_1b - (unsigned char)4u)  & (unsigned char)31u);
    const uchar256  sr8        = grp_b | ((lane_1b - (unsigned char)8u)  & (unsigned char)31u);
    const uchar256  sr16       = grp_b | ((lane_1b - (unsigned char)16u) & (unsigned char)31u);
    const uchar256  sh_b15     = grp_b | ((unsigned char)30u + (lane_1b & (unsigned char)1u));

    const minifloat256 zf8  = (minifloat256)0;
    const ushort128 z16     = (ushort128)0u;
    const int64     z_i     = (int64)0;
    const uint64    z_u     = (uint64)0u;
    const uchar256  z8      = (uchar256)0u;
    const uint64    all_u   = (uint64)0xFFFFFFFFu;
    const int64     k512_v  = (int64)512;

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const int bi = r >> g_shift;
        const int t  = r & g_mask;
        const int g  = g0 + bi;
        if (g >= n_tiles) continue;

        const int vlim = s_i32_ld_g((__global__ int*)gen_addr((int5){t, g, 0, 0, 0}, valid_lim));
        if (vlim <= 0) {
            v_u32_st_tnsr_partial((int5){0, t, g, 0, 0}, local_bits, z_u, U_words - 1, 0);
            continue;
        }

        const int n_comp      = vlim >> 2;
        const int has_partial = ((vlim & 3) != 0) ? 1 : 0;

        if (n_comp <= 512) {
            const int n_act = n_comp + has_partial;
            const int64 rem_w = (int64)n_act - (lane_i << 5);
            const uint64 part_m = ((uint64)1u << as_uint64(v_i32_max_b(v_i32_min_b(rem_w, (int64)31), z_i))) - (uint64)1u;
            const uint64 out_b = v_u32_sel_geq_i32_b(rem_w, (int64)32, all_u,
                                 v_u32_sel_grt_i32_b(rem_w, z_i, part_m, z_u));
            v_u32_st_tnsr_partial((int5){0, t, g, 0, 0}, local_bits, out_b, U_words - 1, 0);
            continue;
        }

        ushort128 sv0, sv1, sv2, sv3, sv4, sv5, sv6 = z16, sv7 = z16;
        V9LB_LOAD_256(  0, sv0, sv1);
        V9LB_LOAD_256(256, sv2, sv3);
        V9LB_LOAD_256(512, sv4, sv5);
        if (has_8) {
            V9LB_LOAD_256(768, sv6, sv7);
        }

        // Exact 5-Pass Radix-5 Top-512 search over [0 .. 3124] (5^5=3125 > 0x0A10=2576, 4-way = 0 VPU stalls!)
        ushort128 lo_u = z16;
        const int r5_steps[5] = {625, 125, 25, 5, 1};
        #pragma clang loop unroll(disable)
        for (int p = 0; p < 5; ++p) {
            const unsigned short st  = (unsigned short)r5_steps[p];
            const unsigned short st2 = (unsigned short)(st << 1);
            const ushort128 f1 = lo_u + st;
            const ushort128 f2 = lo_u + st2;
            const ushort128 f3 = f2 + st;
            const ushort128 f4 = f2 + st2;
            ushort128 c1 = z16, c2 = z16, c3 = z16, c4 = z16;
            V9LB_ACC4(sv0); V9LB_ACC4(sv1); V9LB_ACC4(sv2); V9LB_ACC4(sv3);
            V9LB_ACC4(sv4); V9LB_ACC4(sv5); V9LB_ACC4(sv6); V9LB_ACC4(sv7);
            const uint64 u1 = as_uint64(c1), u2 = as_uint64(c2);
            const uint64 u3 = as_uint64(c3), u4 = as_uint64(c4);
            int64 n1 = (int64)(u1 & (uint64)0xFFFFu) + (int64)(u1 >> 16);
            int64 n2 = (int64)(u2 & (uint64)0xFFFFu) + (int64)(u2 >> 16);
            int64 n3 = (int64)(u3 & (uint64)0xFFFFu) + (int64)(u3 >> 16);
            int64 n4 = (int64)(u4 & (uint64)0xFFFFu) + (int64)(u4 >> 16);
            V9LB_SUM_BCAST4(n1, n2, n3, n4, sh4, sh2, sh1);
            lo_u = as_ushort128(
                v_u32_sel_geq_i32_b(n4, k512_v, as_uint64(f4),
                v_u32_sel_geq_i32_b(n3, k512_v, as_uint64(f3),
                v_u32_sel_geq_i32_b(n2, k512_v, as_uint64(f2),
                v_u32_sel_geq_i32_b(n1, k512_v, as_uint64(f1), as_uint64(lo_u))))));
        }
        const ushort128 thr_v = lo_u;

        // 4-accumulator c_gt + c_eq (0 VPU dependency stalls!)
        ushort128 c_gt0 = z16, c_gt1 = z16, c_eq0 = z16, c_eq1 = z16;
        #define V9LB_ACCEQA(XV) do {                                                            \
            c_gt0 = v_u16_add_vb(c_gt0, (unsigned short)1u, 0, c_gt0, v_u16_cmp_grt_b((XV), thr_v), 0); \
            c_eq0 = v_u16_add_vb(c_eq0, (unsigned short)1u, 0, c_eq0, v_u16_cmp_eq_b((XV), thr_v),  0); \
        } while (0)
        #define V9LB_ACCEQB(XV) do {                                                            \
            c_gt1 = v_u16_add_vb(c_gt1, (unsigned short)1u, 0, c_gt1, v_u16_cmp_grt_b((XV), thr_v), 0); \
            c_eq1 = v_u16_add_vb(c_eq1, (unsigned short)1u, 0, c_eq1, v_u16_cmp_eq_b((XV), thr_v),  0); \
        } while (0)
        V9LB_ACCEQA(sv0); V9LB_ACCEQB(sv1); V9LB_ACCEQA(sv2); V9LB_ACCEQB(sv3);
        V9LB_ACCEQA(sv4); V9LB_ACCEQB(sv5); V9LB_ACCEQA(sv6); V9LB_ACCEQB(sv7);
        #undef V9LB_ACCEQA
        #undef V9LB_ACCEQB

        const ushort128 c_gt = c_gt0 + c_gt1;
        const ushort128 c_eq = c_eq0 + c_eq1;
        const uint64 ugt = as_uint64(c_gt);
        int64 n_gt_v = (int64)(ugt & (uint64)0xFFFFu) + (int64)(ugt >> 16);
        V9LB_SUM_BCAST1(n_gt_v, sh4, sh2, sh1);
        const int64 rem_eq_i     = v_i32_max_b(k512_v - n_gt_v, z_i);
        const ushort128 rem_eq_u = v9lb_bcast_i32_to_u16(rem_eq_i);

        // Hoisted-constant 128-lane exclusive prefix sum on c_eq
        ushort128 ps = c_eq;
        ps = v_u16_add_vb(ps, V9LB_SHUF_U16(ps, sr2),  0, ps, ge1, 0);
        ps = v_u16_add_vb(ps, V9LB_SHUF_U16(ps, sr4),  0, ps, ge2, 0);
        ps = v_u16_add_vb(ps, V9LB_SHUF_U16(ps, sr8),  0, ps, ge4, 0);
        ps = v_u16_add_vb(ps, V9LB_SHUF_U16(ps, sr16), 0, ps, ge8, 0);
        const ushort128 gtot = V9LB_SHUF_U16(ps, sh_b15);
        const ushort128 gsw  = v_u16_mov_group_b(gtot, DM_ALL_MASK, DM_SWAP_GRP, gtot);
        ps = v_u16_add_vb(ps, gsw, 0, ps, is_g0, 1);
        ushort128 dgt = gtot + gsw;
        dgt += V9LB_DG_U16(dgt, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
        dgt += V9LB_DG_U16(dgt, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);
        ps  += V9LB_DG_U16(dgt, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);
        const ushort128 ps_eq   = ps - c_eq;
        const ushort128 quota16 = v_u16_sel_grt_u16_b(rem_eq_u, ps_eq, rem_eq_u - ps_eq, z16);

        // 4-vector lockstep bitmask pack (sv6=sv7=0 when !has_8 -> harmlessly packs 0 into lanes 24..31 which partial store ignores!)
        ushort128 seen16 = z16;
        uint64 out_bits  = z_u;
        V9LB_PACK_QUAD(sv0, sv1, sv2, sv3,  0);
        V9LB_PACK_QUAD(sv4, sv5, sv6, sv7, 16);

        if (has_partial && n_comp < M_sel) {
            const uint64 w_pt = (uint64)(n_comp >> 5);
            const uint64 b_pt = (uint64)1u << (n_comp & 31);
            out_bits = v_u32_sel_eq_u32_b(lanes_u, w_pt, out_bits | b_pt, out_bits);
        }

        v_u32_st_tnsr_partial((int5){0, t, g, 0, 0}, local_bits, out_bits, U_words - 1, 0);
    }
}
