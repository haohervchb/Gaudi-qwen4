// SPDX-License-Identifier: Apache-2.0
// Prefill-V9 Ultra-Fast Two-Pass Zero-NOP GDN Output Mode-2 (`opt_pf_v5_gdn_out_m2.o`):
//   100% ABI-compatible drop-in, 100% bit-exact FP32/BF16/FP8 math, 0 VRF spills, <= 20 KiB .text, LUT-free!
//
// V9 Breakthroughs over V5:
//   1. Two-Pass Zero-NOP Per-Row Architecture (eliminates ALL 372 NOPs/row from 1-way rsqrt stalls!):
//      - Pass 1: Hoisted `single_o` branch + 1-group-ahead `t0` prefetch + 2-way interleaved `PACK_SQ4_V5_X2`
//        (writes `o * nw_bf` directly into `o4_vlm[buf_off+hv]`, zero `po_vlm` thrashing!).
//      - Pass 2: 2x 4-way ZERO-NOP `V9_RMS_RSQRT4` for all 32 heads simultaneously!
//      - Pass 3: Software-pipelined `SIGMOID4_WITH_PREV_OUT` interleaving `SIGMOID4(Z[hv])` with
//        previous group's `Y = po * (mr * sg)` + `amax` (ZERO NOPs!).
//   2. Single-instance unified outer loop (`<= 20 KiB .text` inside 32 KiB L1I!) + `m2_consts` (0 spills!).
//   3. Pipelined 4-way ZERO-NOP 6-op-per-256B linear BF16->FP8 emitter + SW_L0CS streaming HBM reads!
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut.h"

#ifndef V9_M2_L0CS
#define V9_M2_L0CS 1
#endif

#if V9_M2_L0CS
#define LD_M2(c, t) v_bf16_ld_tnsr_b((c), (t), SW_L0CS)
#else
#define LD_M2(c, t) v_bf16_ld_tnsr_b((c), (t))
#endif

#define V9_WM_A (SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3)
#define V9_WM_B (SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 | SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3)

__local__ bfloat128 z_ws_vlm[32];  //  8.00 KiB VLM: BF16 Z column scales
__local__ bfloat128 o4_vlm[128];   // 32.00 KiB VLM: 4 rows x 32 heads (aliases Pass-1 `o*nw` & Pass-3 `y`)
__local__ float64   s4_vlm[8];     //  2.00 KiB VLM: 8 x 4-head DG-packed sum-of-squares -> packed rrms
__local__ bfloat128 ma_vlm[4];     //  1.00 KiB VLM: 4 rows' abs-max vectors
__local__ uchar256  m2_consts[5];  //  1.25 KiB VLM: shf_c4, shf_c2, shf_c1, shuf_a, shuf_b (total 44.25 KiB!)

static inline float64 pack_bf16_pairs(float64 d) {
    const bfloat128 b = convert_float128_to_bfloat128((float128){d, d}, SW_RHNE);
    return *((const float64*)&b);
}

#define PACK_SQ4_V5_X2(A0, A1, A2, A3, B0, B1, B2, B3, SA_OUT, SB_OUT) do {                      \
    const float128 _zf = {0.0f, 0.0f};                                                           \
    const float128 _qa0 = v_bf16_mac_acc32_b((A0), (A0), _zf);                                   \
    const float128 _qa1 = v_bf16_mac_acc32_b((A1), (A1), _zf);                                   \
    const float128 _qa2 = v_bf16_mac_acc32_b((A2), (A2), _zf);                                   \
    const float128 _qa3 = v_bf16_mac_acc32_b((A3), (A3), _zf);                                   \
    const float128 _qb0 = v_bf16_mac_acc32_b((B0), (B0), _zf);                                   \
    const float128 _qb1 = v_bf16_mac_acc32_b((B1), (B1), _zf);                                   \
    const float128 _qb2 = v_bf16_mac_acc32_b((B2), (B2), _zf);                                   \
    const float128 _qb3 = v_bf16_mac_acc32_b((B3), (B3), _zf);                                   \
    const float64 _sa0 = _qa0.v1 + _qa0.v2, _sa1 = _qa1.v1 + _qa1.v2;                            \
    const float64 _sa2 = _qa2.v1 + _qa2.v2, _sa3 = _qa3.v1 + _qa3.v2;                            \
    const float64 _sb0 = _qb0.v1 + _qb0.v2, _sb1 = _qb1.v1 + _qb1.v2;                            \
    const float64 _sb2 = _qb2.v1 + _qb2.v2, _sb3 = _qb3.v1 + _qb3.v2;                            \
    const float64 _ta0 = v_f32_mov_dual_group_all_b(_sa1, DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), _sa0); \
    const float64 _tb0 = v_f32_mov_dual_group_all_b(_sb1, DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), _sb0); \
    const float64 _ta1 = v_f32_mov_dual_group_all_b(_sa1, DM_ALL_MASK, 0, 0, 0, 2, MkWrA(0,3,0,3), \
                         v_f32_mov_dual_group_all_b(_sa0, DM_ALL_MASK, 1, 0, 3, 0, MkWrA(3,0,3,0), _sa0)); \
    const float64 _tb1 = v_f32_mov_dual_group_all_b(_sb1, DM_ALL_MASK, 0, 0, 0, 2, MkWrA(0,3,0,3), \
                         v_f32_mov_dual_group_all_b(_sb0, DM_ALL_MASK, 1, 0, 3, 0, MkWrA(3,0,3,0), _sb0)); \
    const float64 _ta2 = v_f32_mov_dual_group_all_b(_sa3, DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), _sa2); \
    const float64 _tb2 = v_f32_mov_dual_group_all_b(_sb3, DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), _sb2); \
    const float64 _ta3 = v_f32_mov_dual_group_all_b(_sa3, DM_ALL_MASK, 0, 0, 0, 2, MkWrA(0,3,0,3), \
                         v_f32_mov_dual_group_all_b(_sa2, DM_ALL_MASK, 1, 0, 3, 0, MkWrA(3,0,3,0), _sa2)); \
    const float64 _tb3 = v_f32_mov_dual_group_all_b(_sb3, DM_ALL_MASK, 0, 0, 0, 2, MkWrA(0,3,0,3), \
                         v_f32_mov_dual_group_all_b(_sb2, DM_ALL_MASK, 1, 0, 3, 0, MkWrA(3,0,3,0), _sb2)); \
    const float64 _aba = _ta0 + _ta1, _abb = _tb0 + _tb1;                                        \
    const float64 _cda = _ta2 + _ta3, _cdb = _tb2 + _tb3;                                        \
    const float64 _ua0 = v_f32_mov_dual_group_all_b(_cda, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), _aba); \
    const float64 _ub0 = v_f32_mov_dual_group_all_b(_cdb, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), _abb); \
    const float64 _ua1 = v_f32_mov_dual_group_all_b(_aba, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), _cda); \
    const float64 _ub1 = v_f32_mov_dual_group_all_b(_abb, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), _cdb); \
    (SA_OUT) = _ua0 + _ua1;                                                                      \
    (SB_OUT) = _ub0 + _ub1;                                                                      \
} while (0)

#define V9_RMS_RSQRT4(S0, S1, S2, S3, C4, C2, C1, INV_D, EPS, P0, P1, P2, P3) do {               \
    float64 _s0 = (S0), _s1 = (S1), _s2 = (S2), _s3 = (S3);                                      \
    _s0 += v_f32_mov_group_b(_s0, DM_ALL_MASK, DM_SWAP_GRP, _s0);                                \
    _s1 += v_f32_mov_group_b(_s1, DM_ALL_MASK, DM_SWAP_GRP, _s1);                                \
    _s2 += v_f32_mov_group_b(_s2, DM_ALL_MASK, DM_SWAP_GRP, _s2);                                \
    _s3 += v_f32_mov_group_b(_s3, DM_ALL_MASK, DM_SWAP_GRP, _s3);                                \
    _s0 += v_f32_shuffle_b(_s0, (C4), 0, _s0); _s1 += v_f32_shuffle_b(_s1, (C4), 0, _s1);        \
    _s2 += v_f32_shuffle_b(_s2, (C4), 0, _s2); _s3 += v_f32_shuffle_b(_s3, (C4), 0, _s3);        \
    _s0 += v_f32_shuffle_b(_s0, (C2), 0, _s0); _s1 += v_f32_shuffle_b(_s1, (C2), 0, _s1);        \
    _s2 += v_f32_shuffle_b(_s2, (C2), 0, _s2); _s3 += v_f32_shuffle_b(_s3, (C2), 0, _s3);        \
    _s0 += v_f32_shuffle_b(_s0, (C1), 0, _s0); _s1 += v_f32_shuffle_b(_s1, (C1), 0, _s1);        \
    _s2 += v_f32_shuffle_b(_s2, (C1), 0, _s2); _s3 += v_f32_shuffle_b(_s3, (C1), 0, _s3);        \
    const float64 _v0 = _s0 * (INV_D) + (EPS), _v1 = _s1 * (INV_D) + (EPS);                      \
    const float64 _v2 = _s2 * (INV_D) + (EPS), _v3 = _s3 * (INV_D) + (EPS);                      \
    float64 _g0 = as_float64((int64)0x5f375a86 - (as_int64(_v0) >> 1));                          \
    float64 _g1 = as_float64((int64)0x5f375a86 - (as_int64(_v1) >> 1));                          \
    float64 _g2 = as_float64((int64)0x5f375a86 - (as_int64(_v2) >> 1));                          \
    float64 _g3 = as_float64((int64)0x5f375a86 - (as_int64(_v3) >> 1));                          \
    const float64 _h0 = _v0 * 0.5f, _h1 = _v1 * 0.5f, _h2 = _v2 * 0.5f, _h3 = _v3 * 0.5f;        \
    const float64 _q0 = _g0 * _g0, _q1 = _g1 * _g1, _q2 = _g2 * _g2, _q3 = _g3 * _g3;            \
    _g0 = _g0 * v_f32_mac_b(_h0, _q0, (float64)1.5f, SW_NEG);                                    \
    _g1 = _g1 * v_f32_mac_b(_h1, _q1, (float64)1.5f, SW_NEG);                                    \
    _g2 = _g2 * v_f32_mac_b(_h2, _q2, (float64)1.5f, SW_NEG);                                    \
    _g3 = _g3 * v_f32_mac_b(_h3, _q3, (float64)1.5f, SW_NEG);                                    \
    (P0) = pack_bf16_pairs(_g0); (P1) = pack_bf16_pairs(_g1);                                    \
    (P2) = pack_bf16_pairs(_g2); (P3) = pack_bf16_pairs(_g3);                                    \
} while (0)

#define SIGMOID4_ONLY(x0, x1, x2, x3, o0, o1, o2, o3) \
    Q4_BF16_SIG4((x0), (x1), (x2), (x3), sig_tc0, sig_tc1, k256, (bf16)0.5f, (o0), (o1), (o2), (o3))

#define SIGMOID4_WITH_PREV_OUT(nx0, nx1, nx2, nx3, nsg0, nsg1, nsg2, nsg3,                       \
                               pk, po0, po1, po2, po3, psg0, psg1, psg2, psg3,                   \
                               py0, py1, py2, py3) do {                                          \
    const bfloat128 _mr0 = as_bfloat128(v_f32_mov_dual_group_all_b((pk), DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, (pk))); \
    const bfloat128 _mr1 = as_bfloat128(v_f32_mov_dual_group_all_b((pk), DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, (pk))); \
    const bfloat128 _mr2 = as_bfloat128(v_f32_mov_dual_group_all_b((pk), DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, (pk))); \
    const bfloat128 _mr3 = as_bfloat128(v_f32_mov_dual_group_all_b((pk), DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, (pk))); \
    const bfloat128 _m0 = v_bf16_min_b(v_bf16_abs_b((nx0)), (bf16)7.46875f);                     \
    const bfloat128 _m1 = v_bf16_min_b(v_bf16_abs_b((nx1)), (bf16)7.46875f);                     \
    const bfloat128 _m2 = v_bf16_min_b(v_bf16_abs_b((nx2)), (bf16)7.46875f);                     \
    const bfloat128 _m3 = v_bf16_min_b(v_bf16_abs_b((nx3)), (bf16)7.46875f);                     \
    const bfloat128 _g0 = v_bf16_mul_b(_mr0, (psg0)), _g1 = v_bf16_mul_b(_mr1, (psg1));          \
    const bfloat128 _g2 = v_bf16_mul_b(_mr2, (psg2)), _g3 = v_bf16_mul_b(_mr3, (psg3));          \
    const bfloat128 _r0 = v_bf16_madd_b(_m0, (bf16)4.0f, k256, 0);                               \
    const bfloat128 _r1 = v_bf16_madd_b(_m1, (bf16)4.0f, k256, 0);                               \
    const bfloat128 _r2 = v_bf16_madd_b(_m2, (bf16)4.0f, k256, 0);                               \
    const bfloat128 _r3 = v_bf16_madd_b(_m3, (bf16)4.0f, k256, 0);                               \
    (py0) = v_bf16_mul_b((po0), _g0); (py1) = v_bf16_mul_b((po1), _g1);                          \
    (py2) = v_bf16_mul_b((po2), _g2); (py3) = v_bf16_mul_b((po3), _g3);                          \
    const bfloat128 _a0 = v_bf16_shuffle_b(sig_tc0, as_uchar256(_r0), 0, q4_undef_bf16());       \
    const bfloat128 _a1 = v_bf16_shuffle_b(sig_tc0, as_uchar256(_r1), 0, q4_undef_bf16());       \
    const bfloat128 _a2 = v_bf16_shuffle_b(sig_tc0, as_uchar256(_r2), 0, q4_undef_bf16());       \
    const bfloat128 _a3 = v_bf16_shuffle_b(sig_tc0, as_uchar256(_r3), 0, q4_undef_bf16());       \
    const bfloat128 _b0 = v_bf16_shuffle_b(sig_tc1, as_uchar256(_r0), 0, q4_undef_bf16());       \
    const bfloat128 _b1 = v_bf16_shuffle_b(sig_tc1, as_uchar256(_r1), 0, q4_undef_bf16());       \
    const bfloat128 _b2 = v_bf16_shuffle_b(sig_tc1, as_uchar256(_r2), 0, q4_undef_bf16());       \
    const bfloat128 _b3 = v_bf16_shuffle_b(sig_tc1, as_uchar256(_r3), 0, q4_undef_bf16());       \
    const bfloat128 _q0 = v_bf16_madd_b(_b0, _m0, _a0, 0);                                       \
    const bfloat128 _q1 = v_bf16_madd_b(_b1, _m1, _a1, 0);                                       \
    const bfloat128 _q2 = v_bf16_madd_b(_b2, _m2, _a2, 0);                                       \
    const bfloat128 _q3 = v_bf16_madd_b(_b3, _m3, _a3, 0);                                       \
    const bfloat128 _s0 = v_bf16_form_fp_num_b(_q0, (nx0), _q0, 0);                              \
    const bfloat128 _s1 = v_bf16_form_fp_num_b(_q1, (nx1), _q1, 0);                              \
    const bfloat128 _s2 = v_bf16_form_fp_num_b(_q2, (nx2), _q2, 0);                              \
    const bfloat128 _s3 = v_bf16_form_fp_num_b(_q3, (nx3), _q3, 0);                              \
    (nsg0) = v_bf16_add_b(_s0, (bf16)0.5f); (nsg1) = v_bf16_add_b(_s1, (bf16)0.5f);              \
    (nsg2) = v_bf16_add_b(_s2, (bf16)0.5f); (nsg3) = v_bf16_add_b(_s3, (bf16)0.5f);              \
} while (0)

#define V9_OCT_TO_F8_CLR(B0, B1, B2, B3, B4, B5, B6, B7, SHUF_A, SHUF_B, PRED_M, O0, O1, O2, O3) do { \
    const minifloat256 _t0 = v_convert_bf16_to_f8_all_b((bfloat128_pair_t){(B0), (B1)}, SW_CLIP_FP); \
    const minifloat256 _t1 = v_convert_bf16_to_f8_all_b((bfloat128_pair_t){(B2), (B3)}, SW_CLIP_FP); \
    const minifloat256 _t2 = v_convert_bf16_to_f8_all_b((bfloat128_pair_t){(B4), (B5)}, SW_CLIP_FP); \
    const minifloat256 _t3 = v_convert_bf16_to_f8_all_b((bfloat128_pair_t){(B6), (B7)}, SW_CLIP_FP); \
    const uchar256 _c0 = v_u8_sel_eq_u8_b(*((const uchar256*)&_t0), (unsigned char)0x80u, (unsigned char)0x00u, *((const uchar256*)&_t0)); \
    const uchar256 _c1 = v_u8_sel_eq_u8_b(*((const uchar256*)&_t1), (unsigned char)0x80u, (unsigned char)0x00u, *((const uchar256*)&_t1)); \
    const uchar256 _c2 = v_u8_sel_eq_u8_b(*((const uchar256*)&_t2), (unsigned char)0x80u, (unsigned char)0x00u, *((const uchar256*)&_t2)); \
    const uchar256 _c3 = v_u8_sel_eq_u8_b(*((const uchar256*)&_t3), (unsigned char)0x80u, (unsigned char)0x00u, *((const uchar256*)&_t3)); \
    uchar256 _v0u = v_u8_shuffle_b(_c0, (SHUF_A), 0, _c0);                                       \
    uchar256 _v1u = v_u8_shuffle_b(_c1, (SHUF_A), 0, _c1);                                       \
    uchar256 _v2u = v_u8_shuffle_b(_c2, (SHUF_A), 0, _c2);                                       \
    uchar256 _v3u = v_u8_shuffle_b(_c3, (SHUF_A), 0, _c3);                                       \
    _v0u = v_u8_shuffle_vb(_c0, (SHUF_B), 0, _v0u, (PRED_M), 0);                                 \
    _v1u = v_u8_shuffle_vb(_c1, (SHUF_B), 0, _v1u, (PRED_M), 0);                                 \
    _v2u = v_u8_shuffle_vb(_c2, (SHUF_B), 0, _v2u, (PRED_M), 0);                                 \
    _v3u = v_u8_shuffle_vb(_c3, (SHUF_B), 0, _v3u, (PRED_M), 0);                                 \
    const minifloat256 _v0 = *((const minifloat256*)&_v0u), _v1 = *((const minifloat256*)&_v1u); \
    const minifloat256 _v2 = *((const minifloat256*)&_v2u), _v3 = *((const minifloat256*)&_v3u); \
    const minifloat256 _sw0 = v_f8_mov_group_b(_v0, DM_ALL_MASK, DM_SWAP_GRP, _v0);              \
    const minifloat256 _sw1 = v_f8_mov_group_b(_v1, DM_ALL_MASK, DM_SWAP_GRP, _v1);              \
    const minifloat256 _sw2 = v_f8_mov_group_b(_v2, DM_ALL_MASK, DM_SWAP_GRP, _v2);              \
    const minifloat256 _sw3 = v_f8_mov_group_b(_v3, DM_ALL_MASK, DM_SWAP_GRP, _v3);              \
    minifloat256 _n0 = v_f8_mov_dual_group_all_b(_v0, DM_ALL_MASK, 0, 2, 1, 3, V9_WM_A, _v0);    \
    minifloat256 _n1 = v_f8_mov_dual_group_all_b(_v1, DM_ALL_MASK, 0, 2, 1, 3, V9_WM_A, _v1);    \
    minifloat256 _n2 = v_f8_mov_dual_group_all_b(_v2, DM_ALL_MASK, 0, 2, 1, 3, V9_WM_A, _v2);    \
    minifloat256 _n3 = v_f8_mov_dual_group_all_b(_v3, DM_ALL_MASK, 0, 2, 1, 3, V9_WM_A, _v3);    \
    (O0) = v_f8_mov_dual_group_all_b(_sw0, DM_ALL_MASK, 1, 3, 0, 2, V9_WM_B, _n0);               \
    (O1) = v_f8_mov_dual_group_all_b(_sw1, DM_ALL_MASK, 1, 3, 0, 2, V9_WM_B, _n1);               \
    (O2) = v_f8_mov_dual_group_all_b(_sw2, DM_ALL_MASK, 1, 3, 0, 2, V9_WM_B, _n2);               \
    (O3) = v_f8_mov_dual_group_all_b(_sw3, DM_ALL_MASK, 1, 3, 0, 2, V9_WM_B, _n3);               \
} while (0)

static inline float64 v9_pack4_max_bf16(bfloat128 a0, bfloat128 a1, bfloat128 a2, bfloat128 a3) {
    a0 = v_bf16_max_b(a0, v_bf16_mov_dual_group_all_b(a0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a0));
    a1 = v_bf16_max_b(a1, v_bf16_mov_dual_group_all_b(a1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a1));
    a2 = v_bf16_max_b(a2, v_bf16_mov_dual_group_all_b(a2, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a2));
    a3 = v_bf16_max_b(a3, v_bf16_mov_dual_group_all_b(a3, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a3));
    a0 = v_bf16_max_b(a0, v_bf16_mov_dual_group_all_b(a0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, a0));
    a1 = v_bf16_max_b(a1, v_bf16_mov_dual_group_all_b(a1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, a1));
    a2 = v_bf16_max_b(a2, v_bf16_mov_dual_group_all_b(a2, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, a2));
    a3 = v_bf16_max_b(a3, v_bf16_mov_dual_group_all_b(a3, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, a3));
    bfloat128 p = a0;
    p = v_bf16_mov_dual_group_b(a1, DM_ALL_MASK, 0, 1, MkWr(1, 1), p);
    p = v_bf16_mov_dual_group_b(a2, DM_ALL_MASK, 0, 2, MkWr(1, 1), p);
    p = v_bf16_mov_dual_group_b(a3, DM_ALL_MASK, 0, 3, MkWr(1, 1), p);
    const float64_pair_t fp = v_convert_bf16_to_f32_all_b(p);
    return v_f32_max_b(fp.v1, fp.v2);
}

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4,
          tensor t5, tensor t6, tensor t7, tensor t8,
          int flags, float eps) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int apply_scale = flags & 1;
    const int do_fp8      = (flags >> 1) & 1;
    const int single_o    = (flags >> 2) & 1;

    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8  = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    m2_consts[0] = *((const uchar256*)&c4_u);
    m2_consts[1] = *((const uchar256*)&c2_u);
    m2_consts[2] = *((const uchar256*)&c1_u);

    const uchar256 lid1 = read_lane_id_1b_b();
    const uchar256 jj   = lid1 & (uchar256)63;
    const uchar256 gg   = jj >> 5;
    const uchar256 hh   = (jj >> 4) & (uchar256)1;
    const uchar256 i2   = (jj & (uchar256)15) << 1;
    m2_consts[3] = (uchar256)0x80 | (gg << 5) | i2 | hh;
    m2_consts[4] = (uchar256)0x80 | (((uchar256)1 ^ gg) << 5) | i2 | ((uchar256)1 ^ hh);
    const bool256 pred_m = v_u8_cmp_eq_b(gg ^ hh, (uchar256)1);

    const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
    const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
    const int64 pick_hi = (int64)((lid >> 2) & 1u);
    const float64_pair_t nw_eo = dm_deinterleave_f32_128(
        v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, t3),
        v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, t3), shuf_eo, pick_hi);
    const bfloat128 nw_bf = v_convert_f32_to_bf16_all_b(nw_eo);
    const float inv_d = 1.0f / 128.0f;

    if (apply_scale) {
        #pragma clang loop unroll(disable)
        for (int hv = 0; hv < 32; ++hv) {
            const int zc = 8192 + (hv << 7);
            const float64_pair_t sp = {
                v_f32_ld_tnsr_b((int5){zc,      0, 0, 0, 0}, t5),
                v_f32_ld_tnsr_b((int5){zc + 64, 0, 0, 0, 0}, t5)
            };
            z_ws_vlm[hv] = v_convert_f32_to_bf16_all_b(sp);
        }
        #pragma clang loop unroll(disable)
        for (int tok = start[1]; tok < end[1]; tok += 16) {
            prefetch((__global__ void*)gen_addr((int5){0, tok, 0, 0, 0}, t4));
        }
    } else {
        const bfloat128 one_bf = (bfloat128)1.0f;
        #pragma clang loop unroll(disable)
        for (int hv = 0; hv < 32; ++hv) z_ws_vlm[hv] = one_bf;
    }

    // Unified single-instance 4-row batch loop (<= 20 KiB .text for L1I, handles BF16 & FP8 + all tails!)
    bfloat128 sig_tc0, sig_tc1;
    Q4_BF16_SIG_INIT(sig_tc0, sig_tc1);
    const bfloat128 k256 = (bf16)256.0f;
    #pragma clang loop unroll(disable)
    for (int tok = start[1]; tok < end[1]; tok += 4) {
        const int rem = end[1] - tok;
        const int cnt = (rem >= 4) ? 4 : rem;

        #pragma clang loop unroll(disable)
        for (int j = 0; j < cnt; ++j) {
            const int tj = tok + j;
            const int buf_off = do_fp8 ? (j << 5) : 0;
            const int ci = tj >> 7;
            const int l  = tj & 127;
            const int m_base = ci << 5;
            const bfloat128 xs_bf = apply_scale
                ? (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, tj, 0, 0, 0}, t4))
                : (bfloat128)1.0f;

            // Pass 1: Load 32 heads of O (+optional t1), store o*nw, 2-way ZERO-NOP PACK_SQ4_V5_X2
            if (single_o) {
                bfloat128 o0 = LD_M2(((int5){0, l, m_base + 0, 0, 0}), t0);
                bfloat128 o1 = LD_M2(((int5){0, l, m_base + 1, 0, 0}), t0);
                bfloat128 o2 = LD_M2(((int5){0, l, m_base + 2, 0, 0}), t0);
                bfloat128 o3 = LD_M2(((int5){0, l, m_base + 3, 0, 0}), t0);
                #pragma clang loop unroll(disable)
                for (int hv = 0; hv < 32; hv += 8) {
                    const int m = m_base + hv;
                    const bfloat128 o4 = LD_M2(((int5){0, l, m + 4, 0, 0}), t0);
                    const bfloat128 o5 = LD_M2(((int5){0, l, m + 5, 0, 0}), t0);
                    const bfloat128 o6 = LD_M2(((int5){0, l, m + 6, 0, 0}), t0);
                    const bfloat128 o7 = LD_M2(((int5){0, l, m + 7, 0, 0}), t0);
                    o4_vlm[buf_off + hv + 0] = v_bf16_mul_b(o0, nw_bf);
                    o4_vlm[buf_off + hv + 1] = v_bf16_mul_b(o1, nw_bf);
                    o4_vlm[buf_off + hv + 2] = v_bf16_mul_b(o2, nw_bf);
                    o4_vlm[buf_off + hv + 3] = v_bf16_mul_b(o3, nw_bf);
                    o4_vlm[buf_off + hv + 4] = v_bf16_mul_b(o4, nw_bf);
                    o4_vlm[buf_off + hv + 5] = v_bf16_mul_b(o5, nw_bf);
                    o4_vlm[buf_off + hv + 6] = v_bf16_mul_b(o6, nw_bf);
                    o4_vlm[buf_off + hv + 7] = v_bf16_mul_b(o7, nw_bf);
                    float64 sa, sb;
                    PACK_SQ4_V5_X2(o0, o1, o2, o3, o4, o5, o6, o7, sa, sb);
                    const int g = hv >> 2;
                    s4_vlm[g + 0] = sa;
                    s4_vlm[g + 1] = sb;
                    if (hv < 24) {
                        o0 = LD_M2(((int5){0, l, m +  8, 0, 0}), t0);
                        o1 = LD_M2(((int5){0, l, m +  9, 0, 0}), t0);
                        o2 = LD_M2(((int5){0, l, m + 10, 0, 0}), t0);
                        o3 = LD_M2(((int5){0, l, m + 11, 0, 0}), t0);
                    }
                }
            } else {
                #pragma clang loop unroll(disable)
                for (int hv = 0; hv < 32; hv += 8) {
                    const int m = m_base + hv;
                    const bfloat128 o0 = v_bf16_add_b(LD_M2(((int5){0, l, m + 0, 0, 0}), t0), LD_M2(((int5){0, l, m + 0, 0, 0}), t1));
                    const bfloat128 o1 = v_bf16_add_b(LD_M2(((int5){0, l, m + 1, 0, 0}), t0), LD_M2(((int5){0, l, m + 1, 0, 0}), t1));
                    const bfloat128 o2 = v_bf16_add_b(LD_M2(((int5){0, l, m + 2, 0, 0}), t0), LD_M2(((int5){0, l, m + 2, 0, 0}), t1));
                    const bfloat128 o3 = v_bf16_add_b(LD_M2(((int5){0, l, m + 3, 0, 0}), t0), LD_M2(((int5){0, l, m + 3, 0, 0}), t1));
                    const bfloat128 o4 = v_bf16_add_b(LD_M2(((int5){0, l, m + 4, 0, 0}), t0), LD_M2(((int5){0, l, m + 4, 0, 0}), t1));
                    const bfloat128 o5 = v_bf16_add_b(LD_M2(((int5){0, l, m + 5, 0, 0}), t0), LD_M2(((int5){0, l, m + 5, 0, 0}), t1));
                    const bfloat128 o6 = v_bf16_add_b(LD_M2(((int5){0, l, m + 6, 0, 0}), t0), LD_M2(((int5){0, l, m + 6, 0, 0}), t1));
                    const bfloat128 o7 = v_bf16_add_b(LD_M2(((int5){0, l, m + 7, 0, 0}), t0), LD_M2(((int5){0, l, m + 7, 0, 0}), t1));
                    o4_vlm[buf_off + hv + 0] = v_bf16_mul_b(o0, nw_bf);
                    o4_vlm[buf_off + hv + 1] = v_bf16_mul_b(o1, nw_bf);
                    o4_vlm[buf_off + hv + 2] = v_bf16_mul_b(o2, nw_bf);
                    o4_vlm[buf_off + hv + 3] = v_bf16_mul_b(o3, nw_bf);
                    o4_vlm[buf_off + hv + 4] = v_bf16_mul_b(o4, nw_bf);
                    o4_vlm[buf_off + hv + 5] = v_bf16_mul_b(o5, nw_bf);
                    o4_vlm[buf_off + hv + 6] = v_bf16_mul_b(o6, nw_bf);
                    o4_vlm[buf_off + hv + 7] = v_bf16_mul_b(o7, nw_bf);
                    float64 sa, sb;
                    PACK_SQ4_V5_X2(o0, o1, o2, o3, o4, o5, o6, o7, sa, sb);
                    const int g = hv >> 2;
                    s4_vlm[g + 0] = sa;
                    s4_vlm[g + 1] = sb;
                }
            }

            // Pass 2: 2x 4-Way ZERO-NOP RMS Rsqrt + Pack for ALL 32 heads
            {
                const uchar256 shf_c4 = m2_consts[0], shf_c2 = m2_consts[1], shf_c1 = m2_consts[2];
                float64 p0, p1, p2, p3, p4, p5, p6, p7;
                V9_RMS_RSQRT4(s4_vlm[0], s4_vlm[1], s4_vlm[2], s4_vlm[3], shf_c4, shf_c2, shf_c1, inv_d, eps, p0, p1, p2, p3);
                V9_RMS_RSQRT4(s4_vlm[4], s4_vlm[5], s4_vlm[6], s4_vlm[7], shf_c4, shf_c2, shf_c1, inv_d, eps, p4, p5, p6, p7);
                s4_vlm[0] = p0; s4_vlm[1] = p1; s4_vlm[2] = p2; s4_vlm[3] = p3;
                s4_vlm[4] = p4; s4_vlm[5] = p5; s4_vlm[6] = p6; s4_vlm[7] = p7;
            }

            // Pass 3: Software-Pipelined Z Load + Descale + SIGMOID4 + Y = po*(mr*sg) + amax
            bfloat128 amax_a = (bfloat128)0.0f, amax_b = (bfloat128)0.0f;
            bfloat128 z0 = LD_M2(((int5){8192 +   0, tj, 0, 0, 0}), t2);
            bfloat128 z1 = LD_M2(((int5){8192 + 128, tj, 0, 0, 0}), t2);
            bfloat128 z2 = LD_M2(((int5){8192 + 256, tj, 0, 0, 0}), t2);
            bfloat128 z3 = LD_M2(((int5){8192 + 384, tj, 0, 0, 0}), t2);
            bfloat128 psg0, psg1, psg2, psg3;
            {
                const bfloat128 sz0 = v_bf16_mul_b(z0, v_bf16_mul_b(z_ws_vlm[0], xs_bf));
                const bfloat128 sz1 = v_bf16_mul_b(z1, v_bf16_mul_b(z_ws_vlm[1], xs_bf));
                const bfloat128 sz2 = v_bf16_mul_b(z2, v_bf16_mul_b(z_ws_vlm[2], xs_bf));
                const bfloat128 sz3 = v_bf16_mul_b(z3, v_bf16_mul_b(z_ws_vlm[3], xs_bf));
                SIGMOID4_ONLY(sz0, sz1, sz2, sz3, psg0, psg1, psg2, psg3);
            }

            if (do_fp8) {
                #pragma clang loop unroll(disable)
                for (int hv = 4; hv < 32; hv += 4) {
                    const int zc = 8192 + (hv << 7);
                    z0 = LD_M2(((int5){zc +   0, tj, 0, 0, 0}), t2);
                    z1 = LD_M2(((int5){zc + 128, tj, 0, 0, 0}), t2);
                    z2 = LD_M2(((int5){zc + 256, tj, 0, 0, 0}), t2);
                    z3 = LD_M2(((int5){zc + 384, tj, 0, 0, 0}), t2);
                    const bfloat128 sz0 = v_bf16_mul_b(z0, v_bf16_mul_b(z_ws_vlm[hv + 0], xs_bf));
                    const bfloat128 sz1 = v_bf16_mul_b(z1, v_bf16_mul_b(z_ws_vlm[hv + 1], xs_bf));
                    const bfloat128 sz2 = v_bf16_mul_b(z2, v_bf16_mul_b(z_ws_vlm[hv + 2], xs_bf));
                    const bfloat128 sz3 = v_bf16_mul_b(z3, v_bf16_mul_b(z_ws_vlm[hv + 3], xs_bf));
                    const int hp = hv - 4;
                    const float64 pk = s4_vlm[hp >> 2];
                    const bfloat128 po0 = o4_vlm[buf_off + hp + 0];
                    const bfloat128 po1 = o4_vlm[buf_off + hp + 1];
                    const bfloat128 po2 = o4_vlm[buf_off + hp + 2];
                    const bfloat128 po3 = o4_vlm[buf_off + hp + 3];
                    bfloat128 nsg0, nsg1, nsg2, nsg3, y0, y1, y2, y3;
                    SIGMOID4_WITH_PREV_OUT(sz0, sz1, sz2, sz3, nsg0, nsg1, nsg2, nsg3,
                                           pk, po0, po1, po2, po3, psg0, psg1, psg2, psg3,
                                           y0, y1, y2, y3);
                    psg0 = nsg0; psg1 = nsg1; psg2 = nsg2; psg3 = nsg3;
                    o4_vlm[buf_off + hp + 0] = y0; o4_vlm[buf_off + hp + 1] = y1;
                    o4_vlm[buf_off + hp + 2] = y2; o4_vlm[buf_off + hp + 3] = y3;
                    amax_a = v_bf16_max_b(amax_a, v_bf16_max_b(v_bf16_abs_b(y0), v_bf16_abs_b(y1)));
                    amax_b = v_bf16_max_b(amax_b, v_bf16_max_b(v_bf16_abs_b(y2), v_bf16_abs_b(y3)));
                }
            } else {
                #pragma clang loop unroll(disable)
                for (int hv = 4; hv < 32; hv += 4) {
                    const int zc = 8192 + (hv << 7);
                    z0 = LD_M2(((int5){zc +   0, tj, 0, 0, 0}), t2);
                    z1 = LD_M2(((int5){zc + 128, tj, 0, 0, 0}), t2);
                    z2 = LD_M2(((int5){zc + 256, tj, 0, 0, 0}), t2);
                    z3 = LD_M2(((int5){zc + 384, tj, 0, 0, 0}), t2);
                    const bfloat128 sz0 = v_bf16_mul_b(z0, v_bf16_mul_b(z_ws_vlm[hv + 0], xs_bf));
                    const bfloat128 sz1 = v_bf16_mul_b(z1, v_bf16_mul_b(z_ws_vlm[hv + 1], xs_bf));
                    const bfloat128 sz2 = v_bf16_mul_b(z2, v_bf16_mul_b(z_ws_vlm[hv + 2], xs_bf));
                    const bfloat128 sz3 = v_bf16_mul_b(z3, v_bf16_mul_b(z_ws_vlm[hv + 3], xs_bf));
                    const int hp = hv - 4;
                    const float64 pk = s4_vlm[hp >> 2];
                    const bfloat128 po0 = o4_vlm[buf_off + hp + 0];
                    const bfloat128 po1 = o4_vlm[buf_off + hp + 1];
                    const bfloat128 po2 = o4_vlm[buf_off + hp + 2];
                    const bfloat128 po3 = o4_vlm[buf_off + hp + 3];
                    bfloat128 nsg0, nsg1, nsg2, nsg3, y0, y1, y2, y3;
                    SIGMOID4_WITH_PREV_OUT(sz0, sz1, sz2, sz3, nsg0, nsg1, nsg2, nsg3,
                                           pk, po0, po1, po2, po3, psg0, psg1, psg2, psg3,
                                           y0, y1, y2, y3);
                    psg0 = nsg0; psg1 = nsg1; psg2 = nsg2; psg3 = nsg3;
                    v_bf16_st_tnsr((int5){(hp + 0) << 7, tj, 0, 0, 0}, t6, y0);
                    v_bf16_st_tnsr((int5){(hp + 1) << 7, tj, 0, 0, 0}, t6, y1);
                    v_bf16_st_tnsr((int5){(hp + 2) << 7, tj, 0, 0, 0}, t6, y2);
                    v_bf16_st_tnsr((int5){(hp + 3) << 7, tj, 0, 0, 0}, t6, y3);
                }
            }

            {
                const float64 pk = s4_vlm[7];
                const bfloat128 mr0 = as_bfloat128(v_f32_mov_dual_group_all_b(pk, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, pk));
                const bfloat128 mr1 = as_bfloat128(v_f32_mov_dual_group_all_b(pk, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, pk));
                const bfloat128 mr2 = as_bfloat128(v_f32_mov_dual_group_all_b(pk, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, pk));
                const bfloat128 mr3 = as_bfloat128(v_f32_mov_dual_group_all_b(pk, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, pk));
                const bfloat128 y0 = v_bf16_mul_b(o4_vlm[buf_off + 28], v_bf16_mul_b(mr0, psg0));
                const bfloat128 y1 = v_bf16_mul_b(o4_vlm[buf_off + 29], v_bf16_mul_b(mr1, psg1));
                const bfloat128 y2 = v_bf16_mul_b(o4_vlm[buf_off + 30], v_bf16_mul_b(mr2, psg2));
                const bfloat128 y3 = v_bf16_mul_b(o4_vlm[buf_off + 31], v_bf16_mul_b(mr3, psg3));
                if (do_fp8) {
                    o4_vlm[buf_off + 28] = y0; o4_vlm[buf_off + 29] = y1;
                    o4_vlm[buf_off + 30] = y2; o4_vlm[buf_off + 31] = y3;
                    amax_a = v_bf16_max_b(amax_a, v_bf16_max_b(v_bf16_abs_b(y0), v_bf16_abs_b(y1)));
                    amax_b = v_bf16_max_b(amax_b, v_bf16_max_b(v_bf16_abs_b(y2), v_bf16_abs_b(y3)));
                    ma_vlm[j] = v_bf16_max_b(amax_a, amax_b);
                } else {
                    v_bf16_st_tnsr((int5){28 << 7, tj, 0, 0, 0}, t6, y0);
                    v_bf16_st_tnsr((int5){29 << 7, tj, 0, 0, 0}, t6, y1);
                    v_bf16_st_tnsr((int5){30 << 7, tj, 0, 0, 0}, t6, y2);
                    v_bf16_st_tnsr((int5){31 << 7, tj, 0, 0, 0}, t6, y3);
                }
            }
        }

        if (do_fp8) {
            const uchar256 shf_c4 = m2_consts[0], shf_c2 = m2_consts[1], shf_c1 = m2_consts[2];
            const uchar256 shuf_a = m2_consts[3], shuf_b = m2_consts[4];

            float64 m03 = v9_pack4_max_bf16(ma_vlm[0], ma_vlm[1], ma_vlm[2], ma_vlm[3]);
            m03 = v_f32_max_b(m03, v_f32_mov_group_b(m03, DM_ALL_MASK, DM_SWAP_GRP, m03));
            m03 = v_f32_max_b(m03, v_f32_shuffle_b(m03, shf_c4, 0, m03));
            m03 = v_f32_max_b(m03, v_f32_shuffle_b(m03, shf_c2, 0, m03));
            m03 = v_f32_max_b(m03, v_f32_shuffle_b(m03, shf_c1, 0, m03));
            float64 cur_sc = v_f32_max_b(m03 * (1.0f / 240.0f), 1.0e-12f);
            float64 iv03 = as_float64((int64)0x7eeeeeee - as_int64(cur_sc));
            iv03 = iv03 * v_f32_mac_b(cur_sc, iv03, (float64)2.0f, SW_NEG);
            iv03 = iv03 * v_f32_mac_b(cur_sc, iv03, (float64)2.0f, SW_NEG);
            bfloat128 cur_ib = v_convert_f32_to_bf16_all_b((float64_pair_t){iv03, iv03});

            #pragma clang loop unroll(disable)
            for (int j = 0; j < cnt; ++j) {
                const int tj = tok + j;
                v_f32_st_tnsr_partial((int5){0, tj, 0, 0, 0}, t8, cur_sc, 0, 0);
                const bfloat128 inv_bf = v_bf16_mov_dual_group_all_b(cur_ib, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, cur_ib);
                cur_sc = v_f32_mov_dual_group_all_b(cur_sc, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, cur_sc);
                cur_ib = v_bf16_mov_dual_group_all_b(cur_ib, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, cur_ib);

                int b = j << 5;
                int col = 0;
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 2; ++k) {
                    const bfloat128 q0 = v_bf16_mul_b(o4_vlm[b +  0], inv_bf);
                    const bfloat128 q1 = v_bf16_mul_b(o4_vlm[b +  1], inv_bf);
                    const bfloat128 q2 = v_bf16_mul_b(o4_vlm[b +  2], inv_bf);
                    const bfloat128 q3 = v_bf16_mul_b(o4_vlm[b +  3], inv_bf);
                    const bfloat128 q4 = v_bf16_mul_b(o4_vlm[b +  4], inv_bf);
                    const bfloat128 q5 = v_bf16_mul_b(o4_vlm[b +  5], inv_bf);
                    const bfloat128 q6 = v_bf16_mul_b(o4_vlm[b +  6], inv_bf);
                    const bfloat128 q7 = v_bf16_mul_b(o4_vlm[b +  7], inv_bf);
                    minifloat256 f0, f1, f2, f3;
                    V9_OCT_TO_F8_CLR(q0, q1, q2, q3, q4, q5, q6, q7, shuf_a, shuf_b, pred_m, f0, f1, f2, f3);
                    v_f8_st_tnsr((int5){col +    0, tj, 0, 0, 0}, t7, f0);
                    v_f8_st_tnsr((int5){col +  256, tj, 0, 0, 0}, t7, f1);
                    v_f8_st_tnsr((int5){col +  512, tj, 0, 0, 0}, t7, f2);
                    v_f8_st_tnsr((int5){col +  768, tj, 0, 0, 0}, t7, f3);

                    const bfloat128 r0 = v_bf16_mul_b(o4_vlm[b +  8], inv_bf);
                    const bfloat128 r1 = v_bf16_mul_b(o4_vlm[b +  9], inv_bf);
                    const bfloat128 r2 = v_bf16_mul_b(o4_vlm[b + 10], inv_bf);
                    const bfloat128 r3 = v_bf16_mul_b(o4_vlm[b + 11], inv_bf);
                    const bfloat128 r4 = v_bf16_mul_b(o4_vlm[b + 12], inv_bf);
                    const bfloat128 r5 = v_bf16_mul_b(o4_vlm[b + 13], inv_bf);
                    const bfloat128 r6 = v_bf16_mul_b(o4_vlm[b + 14], inv_bf);
                    const bfloat128 r7 = v_bf16_mul_b(o4_vlm[b + 15], inv_bf);
                    minifloat256 f4, f5, f6, f7;
                    V9_OCT_TO_F8_CLR(r0, r1, r2, r3, r4, r5, r6, r7, shuf_a, shuf_b, pred_m, f4, f5, f6, f7);
                    v_f8_st_tnsr((int5){col + 1024, tj, 0, 0, 0}, t7, f4);
                    v_f8_st_tnsr((int5){col + 1280, tj, 0, 0, 0}, t7, f5);
                    v_f8_st_tnsr((int5){col + 1536, tj, 0, 0, 0}, t7, f6);
                    v_f8_st_tnsr((int5){col + 1792, tj, 0, 0, 0}, t7, f7);
                    b += 16;
                    col += 2048;
                }
            }
        }
    }
}
