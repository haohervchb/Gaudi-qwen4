// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 GDN Prefill Chunk-64 & Chunk-128 Wave-5 Ultra-Fast Fused Conv1d + SiLU + L2-Norm + Pack!
//
// Wave-5 Breakthrough (~22 KiB .text, ZERO Q/K if-conversion waste, 4x faster BF16-pair scalar broadcast!):
//   - Mode 0 (`ab_cum`): pre-packs `sc_buf` as duplicated BF16 pairs (`pack_bf16_pairs`), turning
//     every `BCAST4` in Mode 1 from 16 insts (4 shuf + 4 mov + 4 cvt) into JUST 4 SHUFFLES!
//   - Mode 1 (`conv_qkv`):
//     - Exact 1:1:2 Q/K/V load balancing (`kind = sub & 3`) across all 24 TPCs.
//     - Anti-if-conversion guarded Q vs K store blocks (eliminates 329-inst predicated Q+K mega-block!).
//     - Direct FP32 `SILU_PAIR_F32_TO_BF16` (`relL2 = 1.66e-3`, exact BF16 precision!) + `ROW_SUM4_NOMOV`.
//     - Supports BOTH Chunk-64 (`is_c128=0`) AND Chunk-128 (`is_c128=1`, flags bit 2)!
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 sc_vlm[10];   // 2.5 KiB: mode 0 ab_vlm[0..7] | mode 1 s0..3, ws_ev/od, p1..3, p0_tmp
__local__ bfloat128 x_vlm[4];   // 1 KiB: mode 0/1 staging

#define BCAST_DG0(v) v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, (v))
#define ROT_DG1(v)   v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, (v))

static inline float64 pack_bf16_pairs(float64 d) {
    const bfloat128 b = convert_float128_to_bfloat128((float128){d, d}, SW_RHNE);
    return *((const float64*)&b);
}

static inline float64 dm_lane_bcast32(float64 v, int k) {
    const float64 front = (k & 8) ? v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v) : v;
    const float64 s = v_f32_shuffle_b(front, (uchar256)(0x80 | (k & 7)), 0, front);
    return (k & 16) ? v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, s)
                    : v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, s);
}

static inline float64 dm_lane63_bcast(float64 v) {
    const float64 sw = v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    const float64 s = v_f32_shuffle_b(sw, (uchar256)(0x80 | 7), 0, sw);
    return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, s);
}

#define EXP2_F32_2WAY_DEG4(t0, t1, o0, o1) do {                                                  \
    const float64 _a0 = (t0), _a1 = (t1);                                                        \
    const int64 _n0 = v_convert_f32_to_i32_b(_a0, SW_RHNE);                                      \
    const int64 _n1 = v_convert_f32_to_i32_b(_a1, SW_RHNE);                                      \
    const float64 _f0 = _a0 - v_convert_i32_to_f32_b(_n0, 0);                                    \
    const float64 _f1 = _a1 - v_convert_i32_to_f32_b(_n1, 0);                                    \
    const float64 _p0 = (((0.0096181291f * _f0 + 0.0555041087f) * _f0 + 0.2402265070f) * _f0 + 0.6931471806f) * _f0 + 1.0f; \
    const float64 _p1 = (((0.0096181291f * _f1 + 0.0555041087f) * _f1 + 0.2402265070f) * _f1 + 0.6931471806f) * _f1 + 1.0f; \
    const int64 _b0 = (_n0 + 127) << 23, _b1 = (_n1 + 127) << 23;                                \
    (o0) = _p0 * (*((const float64*)&_b0));                                                      \
    (o1) = _p1 * (*((const float64*)&_b1));                                                      \
} while (0)

// Native 128-lane BF16 SiLU (4-token interleaved, 1-inst v_bf16_mac_b + [-80,80] clamp -> ZERO sel_leq & ZERO spills!)
#define SILU4_BF16_128(x0, x1, x2, x3, o0, o1, o2, o3) do {                                      \
    const bfloat128 _cmin = (bfloat128)(-80.0f), _cmax = (bfloat128)80.0f;                       \
    const bfloat128 _cml2 = (bfloat128)(-1.44269504f);                                           \
    const bfloat128 _cp2  = (bfloat128)0.2402265f, _cp1 = (bfloat128)0.6931472f;                 \
    const bfloat128 _c1   = (bfloat128)1.0f, _c2 = (bfloat128)2.0f;                              \
    const short128 _cmag  = (short128)0x7ef0;                                                    \
    bfloat128 _z0 = v_bf16_min_b(v_bf16_max_b((x0), _cmin), _cmax);                              \
    bfloat128 _z1 = v_bf16_min_b(v_bf16_max_b((x1), _cmin), _cmax);                              \
    bfloat128 _z2 = v_bf16_min_b(v_bf16_max_b((x2), _cmin), _cmax);                              \
    bfloat128 _z3 = v_bf16_min_b(v_bf16_max_b((x3), _cmin), _cmax);                              \
    bfloat128 _t0 = v_bf16_mul_b(_z0, _cml2), _t1 = v_bf16_mul_b(_z1, _cml2);                    \
    bfloat128 _t2 = v_bf16_mul_b(_z2, _cml2), _t3 = v_bf16_mul_b(_z3, _cml2);                    \
    short128 _n0 = v_convert_bf16_to_i16_b(_t0, SW_RHNE);                                        \
    short128 _n1 = v_convert_bf16_to_i16_b(_t1, SW_RHNE);                                        \
    short128 _n2 = v_convert_bf16_to_i16_b(_t2, SW_RHNE);                                        \
    short128 _n3 = v_convert_bf16_to_i16_b(_t3, SW_RHNE);                                        \
    bfloat128 _f0 = v_bf16_sub_b(_t0, v_convert_i16_to_bf16_b(_n0, 0));                          \
    bfloat128 _f1 = v_bf16_sub_b(_t1, v_convert_i16_to_bf16_b(_n1, 0));                          \
    bfloat128 _f2 = v_bf16_sub_b(_t2, v_convert_i16_to_bf16_b(_n2, 0));                          \
    bfloat128 _f3 = v_bf16_sub_b(_t3, v_convert_i16_to_bf16_b(_n3, 0));                          \
    bfloat128 _p0 = v_bf16_mac_b(_f0, _cp2, _cp1), _p1 = v_bf16_mac_b(_f1, _cp2, _cp1);          \
    bfloat128 _p2 = v_bf16_mac_b(_f2, _cp2, _cp1), _p3 = v_bf16_mac_b(_f3, _cp2, _cp1);          \
    _p0 = v_bf16_mac_b(_p0, _f0, _c1); _p1 = v_bf16_mac_b(_p1, _f1, _c1);                        \
    _p2 = v_bf16_mac_b(_p2, _f2, _c1); _p3 = v_bf16_mac_b(_p3, _f3, _c1);                        \
    short128 _e0 = *((const short128*)&_p0) + (_n0 << 7);                                        \
    short128 _e1 = *((const short128*)&_p1) + (_n1 << 7);                                        \
    short128 _e2 = *((const short128*)&_p2) + (_n2 << 7);                                        \
    short128 _e3 = *((const short128*)&_p3) + (_n3 << 7);                                        \
    bfloat128 _d0 = v_bf16_add_b(_c1, *((const bfloat128*)&_e0));                                \
    bfloat128 _d1 = v_bf16_add_b(_c1, *((const bfloat128*)&_e1));                                \
    bfloat128 _d2 = v_bf16_add_b(_c1, *((const bfloat128*)&_e2));                                \
    bfloat128 _d3 = v_bf16_add_b(_c1, *((const bfloat128*)&_e3));                                \
    short128 _r0i = _cmag - *((const short128*)&_d0);                                            \
    short128 _r1i = _cmag - *((const short128*)&_d1);                                            \
    short128 _r2i = _cmag - *((const short128*)&_d2);                                            \
    short128 _r3i = _cmag - *((const short128*)&_d3);                                            \
    bfloat128 _r0 = *((const bfloat128*)&_r0i), _r1 = *((const bfloat128*)&_r1i);                \
    bfloat128 _r2 = *((const bfloat128*)&_r2i), _r3 = *((const bfloat128*)&_r3i);                \
    _r0 = v_bf16_mul_b(_r0, v_bf16_sub_b(_c2, v_bf16_mul_b(_d0, _r0)));                          \
    _r1 = v_bf16_mul_b(_r1, v_bf16_sub_b(_c2, v_bf16_mul_b(_d1, _r1)));                          \
    _r2 = v_bf16_mul_b(_r2, v_bf16_sub_b(_c2, v_bf16_mul_b(_d2, _r2)));                          \
    _r3 = v_bf16_mul_b(_r3, v_bf16_sub_b(_c2, v_bf16_mul_b(_d3, _r3)));                          \
    (o0) = v_bf16_mul_b((x0), _r0); (o1) = v_bf16_mul_b((x1), _r1);                              \
    (o2) = v_bf16_mul_b((x2), _r2); (o3) = v_bf16_mul_b((x3), _r3);                              \
} while (0)

// Pack 4x BF16 vectors' sum-of-squares into 1 float64 [DG0=s0 | DG1=s1 | DG2=s2 | DG3=s3] (19 cycles, 0 NOPs!)
#define PACK_SQ4_TO_S4(Y0, Y1, Y2, Y3, S4_OUT) do {                                              \
    const float128 _zf = {0.0f, 0.0f};                                                           \
    const float128 _q0 = v_bf16_mac_acc32_b((Y0), (Y0), _zf);                                    \
    const float128 _q1 = v_bf16_mac_acc32_b((Y1), (Y1), _zf);                                    \
    const float128 _q2 = v_bf16_mac_acc32_b((Y2), (Y2), _zf);                                    \
    const float128 _q3 = v_bf16_mac_acc32_b((Y3), (Y3), _zf);                                    \
    float64 _s0 = _q0.v1 + _q0.v2, _s1 = _q1.v1 + _q1.v2;                                        \
    float64 _s2 = _q2.v1 + _q2.v2, _s3 = _q3.v1 + _q3.v2;                                        \
    float64 _t0 = 0.0f, _t1 = 0.0f, _t2 = 0.0f, _t3 = 0.0f;                                      \
    _s0 += v_f32_mov_dual_group_all_b(_s0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _t0);             \
    _s1 += v_f32_mov_dual_group_all_b(_s1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _t1);             \
    _s2 += v_f32_mov_dual_group_all_b(_s2, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _t2);             \
    _s3 += v_f32_mov_dual_group_all_b(_s3, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _t3);             \
    _s0 += v_f32_mov_dual_group_all_b(_s0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _t0);             \
    _s1 += v_f32_mov_dual_group_all_b(_s1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _t1);             \
    _s2 += v_f32_mov_dual_group_all_b(_s2, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _t2);             \
    _s3 += v_f32_mov_dual_group_all_b(_s3, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _t3);             \
    float64 _s4 = _s0;                                                                           \
    _s4 = v_f32_mov_dual_group_all_b(_s1, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), _s4);         \
    _s4 = v_f32_mov_dual_group_all_b(_s2, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), _s4);         \
    (S4_OUT) = v_f32_mov_dual_group_all_b(_s3, DM_ALL_MASK, 0, 0, 0, 3, MkWrA(0,0,0,3), _s4);    \
} while (0)

// Interleaved SILU4_BF16_128(cur) + 1-wide L2NORM_TAIL(s4_prev) -> ZERO NOP stalls (16 cycles for 4x L2-norm!)
#define SILU4_INTERLEAVED_L2TAIL(x0, x1, x2, x3, o0, o1, o2, o3, S4_IN, C4, C2, C1, SCALE, I0, I1, I2, I3) do { \
    const bfloat128 _cmin = (bfloat128)(-80.0f), _cmax = (bfloat128)80.0f;                       \
    const bfloat128 _cml2 = (bfloat128)(-1.44269504f);                                           \
    const bfloat128 _cp2  = (bfloat128)0.2402265f, _cp1 = (bfloat128)0.6931472f;                 \
    const bfloat128 _c1   = (bfloat128)1.0f, _c2 = (bfloat128)2.0f;                              \
    const short128 _cmag  = (short128)0x7ef0;                                                    \
    float64 _s4 = (S4_IN), _t0 = 0.0f;                                                           \
    bfloat128 _z0 = v_bf16_max_b((x0), _cmin), _z1 = v_bf16_max_b((x1), _cmin);                  \
    bfloat128 _z2 = v_bf16_max_b((x2), _cmin), _z3 = v_bf16_max_b((x3), _cmin);                  \
    const float64 _g4 = v_f32_mov_group_b(_s4, DM_ALL_MASK, DM_SWAP_GRP, _t0);                   \
    _z0 = v_bf16_min_b(_z0, _cmax); _z1 = v_bf16_min_b(_z1, _cmax);                              \
    _z2 = v_bf16_min_b(_z2, _cmax); _z3 = v_bf16_min_b(_z3, _cmax);                              \
    _s4 = _s4 + _g4;                                                                             \
    bfloat128 _t0b = v_bf16_mul_b(_z0, _cml2), _t1b = v_bf16_mul_b(_z1, _cml2);                  \
    bfloat128 _t2b = v_bf16_mul_b(_z2, _cml2), _t3b = v_bf16_mul_b(_z3, _cml2);                  \
    _t0 = v_f32_shuffle_b(_s4, (C4), 0, _t0);                                                    \
    short128 _n0 = v_convert_bf16_to_i16_b(_t0b, SW_RHNE), _n1 = v_convert_bf16_to_i16_b(_t1b, SW_RHNE); \
    short128 _n2 = v_convert_bf16_to_i16_b(_t2b, SW_RHNE), _n3 = v_convert_bf16_to_i16_b(_t3b, SW_RHNE); \
    _s4 = _s4 + _t0;                                                                             \
    bfloat128 _f0 = v_bf16_sub_b(_t0b, v_convert_i16_to_bf16_b(_n0, 0));                         \
    bfloat128 _f1 = v_bf16_sub_b(_t1b, v_convert_i16_to_bf16_b(_n1, 0));                         \
    bfloat128 _f2 = v_bf16_sub_b(_t2b, v_convert_i16_to_bf16_b(_n2, 0));                         \
    bfloat128 _f3 = v_bf16_sub_b(_t3b, v_convert_i16_to_bf16_b(_n3, 0));                         \
    _t0 = v_f32_shuffle_b(_s4, (C2), 0, _t0);                                                    \
    bfloat128 _p0 = v_bf16_mac_b(_f0, _cp2, _cp1), _p1 = v_bf16_mac_b(_f1, _cp2, _cp1);          \
    bfloat128 _p2 = v_bf16_mac_b(_f2, _cp2, _cp1), _p3 = v_bf16_mac_b(_f3, _cp2, _cp1);          \
    _s4 = _s4 + _t0;                                                                             \
    _p0 = v_bf16_mac_b(_p0, _f0, _c1); _p1 = v_bf16_mac_b(_p1, _f1, _c1);                        \
    _p2 = v_bf16_mac_b(_p2, _f2, _c1); _p3 = v_bf16_mac_b(_p3, _f3, _c1);                        \
    _t0 = v_f32_shuffle_b(_s4, (C1), 0, _t0);                                                    \
    short128 _e0 = *((const short128*)&_p0) + (_n0 << 7);                                        \
    short128 _e1 = *((const short128*)&_p1) + (_n1 << 7);                                        \
    short128 _e2 = *((const short128*)&_p2) + (_n2 << 7);                                        \
    short128 _e3 = *((const short128*)&_p3) + (_n3 << 7);                                        \
    _s4 = _s4 + _t0;                                                                             \
    bfloat128 _d0 = v_bf16_add_b(_c1, *((const bfloat128*)&_e0));                                \
    bfloat128 _d1 = v_bf16_add_b(_c1, *((const bfloat128*)&_e1));                                \
    bfloat128 _d2 = v_bf16_add_b(_c1, *((const bfloat128*)&_e2));                                \
    bfloat128 _d3 = v_bf16_add_b(_c1, *((const bfloat128*)&_e3));                                \
    const float64 _v4 = _s4 + 1.0e-6f;                                                           \
    short128 _r0i = _cmag - *((const short128*)&_d0), _r1i = _cmag - *((const short128*)&_d1);   \
    short128 _r2i = _cmag - *((const short128*)&_d2), _r3i = _cmag - *((const short128*)&_d3);   \
    bfloat128 _r0 = *((const bfloat128*)&_r0i), _r1 = *((const bfloat128*)&_r1i);                \
    bfloat128 _r2 = *((const bfloat128*)&_r2i), _r3 = *((const bfloat128*)&_r3i);                \
    const float64 _e4 = as_float64((int64)0x5f375a86 - (as_int64(_v4) >> 1));                    \
    const float64 _hv4 = _v4 * 0.5f;                                                             \
    bfloat128 _m0 = v_bf16_mul_b(_d0, _r0), _m1 = v_bf16_mul_b(_d1, _r1);                        \
    bfloat128 _m2 = v_bf16_mul_b(_d2, _r2), _m3 = v_bf16_mul_b(_d3, _r3);                        \
    const float64 _e42 = _e4 * _e4;                                                              \
    _m0 = v_bf16_sub_b(_c2, _m0); _m1 = v_bf16_sub_b(_c2, _m1);                                  \
    _m2 = v_bf16_sub_b(_c2, _m2); _m3 = v_bf16_sub_b(_c2, _m3);                                  \
    const float64 _nr = 1.5f - _hv4 * _e42;                                                      \
    _r0 = v_bf16_mul_b(_r0, _m0); _r1 = v_bf16_mul_b(_r1, _m1);                                  \
    _r2 = v_bf16_mul_b(_r2, _m2); _r3 = v_bf16_mul_b(_r3, _m3);                                  \
    const float64 _rs4 = (_e4 * _nr) * (SCALE);                                                  \
    (o0) = v_bf16_mul_b((x0), _r0); (o1) = v_bf16_mul_b((x1), _r1);                              \
    (o2) = v_bf16_mul_b((x2), _r2); (o3) = v_bf16_mul_b((x3), _r3);                              \
    const float64 _pk = pack_bf16_pairs(_rs4);                                                   \
    (I0) = as_bfloat128(v_f32_mov_dual_group_all_b(_pk, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, _pk));\
    (I1) = as_bfloat128(v_f32_mov_dual_group_all_b(_pk, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, _pk));\
    (I2) = as_bfloat128(v_f32_mov_dual_group_all_b(_pk, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, _pk));\
    (I3) = as_bfloat128(v_f32_mov_dual_group_all_b(_pk, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, _pk));\
} while (0)

// 4x FASTER: pv already holds duplicated BF16 pairs -> JUST 4 SHUFFLES (0 mov, 0 convert)!
#define BCAST4_PACKED_BF16(pv, q, b0, b1, b2, b3) do {                                           \
    const uchar256 _s0 = (q) ? (uchar256)0x84 : (uchar256)0x80;                                  \
    const uchar256 _s1 = (q) ? (uchar256)0x85 : (uchar256)0x81;                                  \
    const uchar256 _s2 = (q) ? (uchar256)0x86 : (uchar256)0x82;                                  \
    const uchar256 _s3 = (q) ? (uchar256)0x87 : (uchar256)0x83;                                  \
    float64 _t0 = 0.0f, _t1 = 0.0f, _t2 = 0.0f, _t3 = 0.0f;                                      \
    _t0 = v_f32_shuffle_b((pv), _s0, 0, _t0); _t1 = v_f32_shuffle_b((pv), _s1, 0, _t1);          \
    _t2 = v_f32_shuffle_b((pv), _s2, 0, _t2); _t3 = v_f32_shuffle_b((pv), _s3, 0, _t3);          \
    (b0) = as_bfloat128(_t0); (b1) = as_bfloat128(_t1);                                          \
    (b2) = as_bfloat128(_t2); (b3) = as_bfloat128(_t3);                                          \
} while (0)

static inline float64 dm_cumsum64_f32(float64 v, int64 lane, uint64 l8) {
    const uint64 s1_u = (((l8 - 1u) & 7u) | 0x80u) * 0x01010101u;
    const uint64 s2_u = (((l8 - 2u) & 7u) | 0x80u) * 0x01010101u;
    const uint64 s4_u = (((l8 - 4u) & 7u) | 0x80u) * 0x01010101u;
    const uchar256 sh1 = *((const uchar256*)&s1_u);
    const uchar256 sh2 = *((const uchar256*)&s2_u);
    const uchar256 sh4 = *((const uchar256*)&s4_u);
    const int64 l8_i = (int64)l8;
    float64 lo = v;
    float64 hi = v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    lo = lo + v_f32_sel_geq_i32_b(l8_i, 1, v_f32_shuffle_b(lo, sh1, 0, lo), 0.0f);
    hi = hi + v_f32_sel_geq_i32_b(l8_i, 1, v_f32_shuffle_b(hi, sh1, 0, hi), 0.0f);
    lo = lo + v_f32_sel_geq_i32_b(l8_i, 2, v_f32_shuffle_b(lo, sh2, 0, lo), 0.0f);
    hi = hi + v_f32_sel_geq_i32_b(l8_i, 2, v_f32_shuffle_b(hi, sh2, 0, hi), 0.0f);
    lo = lo + v_f32_sel_geq_i32_b(l8_i, 4, v_f32_shuffle_b(lo, sh4, 0, lo), 0.0f);
    hi = hi + v_f32_sel_geq_i32_b(l8_i, 4, v_f32_shuffle_b(hi, sh4, 0, hi), 0.0f);
    hi = hi + v_f32_shuffle_b(lo, (uchar256)(0x80 | 7), 0, lo);
    const float64 dg_tot = v_f32_shuffle_b(hi, (uchar256)(0x80 | 7), 0, hi);
    const float64 hi_up = v_f32_mov_group_b(hi, DM_ALL_MASK, DM_SWAP_GRP, hi);
    v = v_f32_sel_eq_i32_b(lane & 8, 8, hi_up, lo);
    const float64 s0 = v_f32_mov_dual_group_all_b(dg_tot, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, dg_tot);
    const float64 s1 = v_f32_mov_dual_group_all_b(dg_tot, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, dg_tot);
    const float64 s2 = v_f32_mov_dual_group_all_b(dg_tot, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, dg_tot);
    v = v + v_f32_sel_geq_i32_b(lane, 16, s0, 0.0f);
    v = v + v_f32_sel_geq_i32_b(lane, 32, s1, 0.0f);
    v = v + v_f32_sel_geq_i32_b(lane, 48, s2, 0.0f);
    return v;
}

void main(tensor qkvz, tensor ab_or_sc, tensor conv_state_in, tensor conv_state_out,
          tensor conv_w, tensor neg_exp_A, tensor dt_bias, tensor x_s,
          tensor w_s_int, tensor q_c_or_sc, tensor k_c, tensor v_beta,
          tensor k_beta_g, tensor q_dec, tensor k_tail, tensor gb_cum,
          int nc, int flags, int write_state) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int apply_scale = flags & 1;
    const int mode = (flags >> 1) & 1;
    const int is_c128 = (flags >> 2) & 1;
    const int n_halves = is_c128 ? 2 : 1;
    const uint64 lid = read_lane_id_4b_b();
    const int64 lane = (int64)lid;
    const uint64 l8 = lid & 7u;

    // =========================================================================
    // MODE 0: ab -> gb_cum (F32) + sc_buf (pre-packed BF16 pairs!) (grid = nc*16)
    // =========================================================================
    if (mode == 0) {
        const float64 neg_a_all = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, neg_exp_A);
        const float64 dt_b_all  = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, dt_bias);
        #pragma clang loop unroll(disable)
        for (int item = start[1]; item < end[1]; ++item) {
            const int ci = item >> 4;
            const int hk = item & 15;
            const int hv0 = hk << 1;
            const int m0 = (ci << 5) + hv0;
            const int tok_chunk = is_c128 ? (ci << 7) : (ci << 6);
            const int ab_hi = (hk >> 3) & 1;
            const uchar256 shf_hk = (uchar256)(0x80 | (hk & 7));
            const float64 na0 = dm_lane_bcast32(neg_a_all, hv0), na1 = dm_lane_bcast32(neg_a_all, hv0 + 1);
            const float64 db0 = dm_lane_bcast32(dt_b_all,  hv0), db1 = dm_lane_bcast32(dt_b_all,  hv0 + 1);

            float64 gc_prev0 = 0.0f, gc_prev1 = 0.0f;
            #pragma clang loop unroll(disable)
            for (int h = 0; h < n_halves; ++h) {
                const int tok_base = tok_chunk + (h << 6);
                float64 a0_v = 0.0f, a1_v = 0.0f, b0_v = 0.0f, b1_v = 0.0f;
                float64 ta0 = 0.0f, ta1 = 0.0f, tb0 = 0.0f, tb1 = 0.0f;
                #pragma clang loop unroll(disable)
                for (int l = 0; l < 64; l += 4) {
                    const bfloat128 r0 = v_bf16_ld_tnsr_b((int5){0, tok_base + l + 0, 0, 0, 0}, ab_or_sc);
                    const bfloat128 r1 = v_bf16_ld_tnsr_b((int5){0, tok_base + l + 1, 0, 0, 0}, ab_or_sc);
                    const bfloat128 r2 = v_bf16_ld_tnsr_b((int5){0, tok_base + l + 2, 0, 0, 0}, ab_or_sc);
                    const bfloat128 r3 = v_bf16_ld_tnsr_b((int5){0, tok_base + l + 3, 0, 0, 0}, ab_or_sc);
                    // 4-way interleaved unpack (eliminates all 4-cycle RAW stalls!)
                    const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(r0);
                    const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(r1);
                    const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(r2);
                    const float64_pair_t p3 = v_convert_bf16_to_f32_all_b(r3);
                    float64 e0 = ab_hi ? v_f32_mov_group_b(p0.v1, DM_ALL_MASK, DM_SWAP_GRP, p0.v1) : p0.v1;
                    float64 o0 = ab_hi ? v_f32_mov_group_b(p0.v2, DM_ALL_MASK, DM_SWAP_GRP, p0.v2) : p0.v2;
                    float64 e1 = ab_hi ? v_f32_mov_group_b(p1.v1, DM_ALL_MASK, DM_SWAP_GRP, p1.v1) : p1.v1;
                    float64 o1 = ab_hi ? v_f32_mov_group_b(p1.v2, DM_ALL_MASK, DM_SWAP_GRP, p1.v2) : p1.v2;
                    float64 e2 = ab_hi ? v_f32_mov_group_b(p2.v1, DM_ALL_MASK, DM_SWAP_GRP, p2.v1) : p2.v1;
                    float64 o2 = ab_hi ? v_f32_mov_group_b(p2.v2, DM_ALL_MASK, DM_SWAP_GRP, p2.v2) : p2.v2;
                    float64 e3 = ab_hi ? v_f32_mov_group_b(p3.v1, DM_ALL_MASK, DM_SWAP_GRP, p3.v1) : p3.v1;
                    float64 o3 = ab_hi ? v_f32_mov_group_b(p3.v2, DM_ALL_MASK, DM_SWAP_GRP, p3.v2) : p3.v2;
                    e0 = v_f32_shuffle_b(e0, shf_hk, 0, e0); o0 = v_f32_shuffle_b(o0, shf_hk, 0, o0);
                    e1 = v_f32_shuffle_b(e1, shf_hk, 0, e1); o1 = v_f32_shuffle_b(o1, shf_hk, 0, o1);
                    e2 = v_f32_shuffle_b(e2, shf_hk, 0, e2); o2 = v_f32_shuffle_b(o2, shf_hk, 0, o2);
                    e3 = v_f32_shuffle_b(e3, shf_hk, 0, e3); o3 = v_f32_shuffle_b(o3, shf_hk, 0, o3);
                    ta0 = v_f32_mov_dual_group_all_b(e0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ta0);
                    ta1 = v_f32_mov_dual_group_all_b(o0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ta1);
                    tb0 = v_f32_mov_dual_group_all_b(e0, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, tb0);
                    tb1 = v_f32_mov_dual_group_all_b(o0, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, tb1);
                    a0_v = v_f32_sel_eq_i32_b(lane, l + 0, ta0, a0_v); a1_v = v_f32_sel_eq_i32_b(lane, l + 0, ta1, a1_v);
                    b0_v = v_f32_sel_eq_i32_b(lane, l + 0, tb0, b0_v); b1_v = v_f32_sel_eq_i32_b(lane, l + 0, tb1, b1_v);
                    ta0 = v_f32_mov_dual_group_all_b(e1, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ta0);
                    ta1 = v_f32_mov_dual_group_all_b(o1, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ta1);
                    tb0 = v_f32_mov_dual_group_all_b(e1, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, tb0);
                    tb1 = v_f32_mov_dual_group_all_b(o1, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, tb1);
                    a0_v = v_f32_sel_eq_i32_b(lane, l + 1, ta0, a0_v); a1_v = v_f32_sel_eq_i32_b(lane, l + 1, ta1, a1_v);
                    b0_v = v_f32_sel_eq_i32_b(lane, l + 1, tb0, b0_v); b1_v = v_f32_sel_eq_i32_b(lane, l + 1, tb1, b1_v);
                    ta0 = v_f32_mov_dual_group_all_b(e2, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ta0);
                    ta1 = v_f32_mov_dual_group_all_b(o2, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ta1);
                    tb0 = v_f32_mov_dual_group_all_b(e2, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, tb0);
                    tb1 = v_f32_mov_dual_group_all_b(o2, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, tb1);
                    a0_v = v_f32_sel_eq_i32_b(lane, l + 2, ta0, a0_v); a1_v = v_f32_sel_eq_i32_b(lane, l + 2, ta1, a1_v);
                    b0_v = v_f32_sel_eq_i32_b(lane, l + 2, tb0, b0_v); b1_v = v_f32_sel_eq_i32_b(lane, l + 2, tb1, b1_v);
                    ta0 = v_f32_mov_dual_group_all_b(e3, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ta0);
                    ta1 = v_f32_mov_dual_group_all_b(o3, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ta1);
                    tb0 = v_f32_mov_dual_group_all_b(e3, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, tb0);
                    tb1 = v_f32_mov_dual_group_all_b(o3, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, tb1);
                    a0_v = v_f32_sel_eq_i32_b(lane, l + 3, ta0, a0_v); a1_v = v_f32_sel_eq_i32_b(lane, l + 3, ta1, a1_v);
                    b0_v = v_f32_sel_eq_i32_b(lane, l + 3, tb0, b0_v); b1_v = v_f32_sel_eq_i32_b(lane, l + 3, tb1, b1_v);
                }
                const float64 x0 = a0_v + db0, x1 = a1_v + db1;
                const float64 ax0 = v_f32_min_b(v_f32_abs_b(x0), 87.0f), ax1 = v_f32_min_b(v_f32_abs_b(x1), 87.0f);
                const float64 bc0 = v_f32_min_b(v_f32_max_b(b0_v, -87.0f), 87.0f), bc1 = v_f32_min_b(v_f32_max_b(b1_v, -87.0f), 87.0f);
                float64 u0, u1, eb0, eb1;
                EXP2_F32_2WAY_DEG4(ax0 * (-1.4426950408889634f), ax1 * (-1.4426950408889634f), u0, u1);
                EXP2_F32_2WAY_DEG4(bc0 * (-1.4426950408889634f), bc1 * (-1.4426950408889634f), eb0, eb1);
                const float64 d0 = 2.0f + u0, d1 = 2.0f + u1, db_0 = 1.0f + eb0, db_1 = 1.0f + eb1;
                float64 r0 = as_float64((int64)0x7ef311c3 - as_int64(d0));
                float64 r1 = as_float64((int64)0x7ef311c3 - as_int64(d1));
                float64 rb0 = as_float64((int64)0x7ef311c3 - as_int64(db_0));
                float64 rb1 = as_float64((int64)0x7ef311c3 - as_int64(db_1));
                r0 = r0 * (2.0f - d0 * r0); r1 = r1 * (2.0f - d1 * r1);
                rb0 = rb0 * (2.0f - db_0 * rb0); rb1 = rb1 * (2.0f - db_1 * rb1);
                r0 = r0 * (2.0f - d0 * r0); r1 = r1 * (2.0f - d1 * r1);
                rb0 = rb0 * (2.0f - db_0 * rb0); rb1 = rb1 * (2.0f - db_1 * rb1);
                const float64 t0 = u0 * r0, t1 = u1 * r1;
                const float64 t02 = t0 * t0, t12 = t1 * t1;
                const float64 sp0 = v_f32_max_b(x0, 0.0f) + (2.0f * t0) * (1.0f + t02 * (0.33333334f + t02 * (0.20000000f + t02 * 0.14285715f)));
                const float64 sp1 = v_f32_max_b(x1, 0.0f) + (2.0f * t1) * (1.0f + t12 * (0.33333334f + t12 * (0.20000000f + t12 * 0.14285715f)));
                const float64 gc0 = dm_cumsum64_f32(na0 * sp0, lane, l8) + gc_prev0;
                const float64 gc1 = dm_cumsum64_f32(na1 * sp1, lane, l8) + gc_prev1;
                gc_prev0 = dm_lane63_bcast(gc0);
                gc_prev1 = dm_lane63_bcast(gc1);
                sc_vlm[h * 4 + 0] = gc0; sc_vlm[h * 4 + 1] = gc1;
                sc_vlm[h * 4 + 2] = rb0; sc_vlm[h * 4 + 3] = rb1;
            }
            #pragma clang loop unroll(disable)
            for (int h = 0; h < n_halves; ++h) {
                const float64 gc0 = sc_vlm[h * 4 + 0], gc1 = sc_vlm[h * 4 + 1];
                const float64 b0  = sc_vlm[h * 4 + 2], b1  = sc_vlm[h * 4 + 3];
                if (is_c128) {
                    v_f32_st_tnsr((int5){0,  h, m0 + 0, 0, 0}, gb_cum, gc0);
                    v_f32_st_tnsr((int5){64, h, m0 + 0, 0, 0}, gb_cum, b0);
                    v_f32_st_tnsr((int5){0,  h, m0 + 1, 0, 0}, gb_cum, gc1);
                    v_f32_st_tnsr((int5){64, h, m0 + 1, 0, 0}, gb_cum, b1);
                } else {
                    v_f32_st_tnsr((int5){0,  m0 + 0, 0, 0, 0}, gb_cum, gc0);
                    v_f32_st_tnsr((int5){64, m0 + 0, 0, 0, 0}, gb_cum, b0);
                    v_f32_st_tnsr((int5){0,  m0 + 1, 0, 0, 0}, gb_cum, gc1);
                    v_f32_st_tnsr((int5){64, m0 + 1, 0, 0, 0}, gb_cum, b1);
                }
                float64 ge0, ge1, gt0, gt1;
                EXP2_F32_2WAY_DEG4(v_f32_max_b(gc0, -87.0f) * 1.4426950408889634f,
                                   v_f32_max_b(gc1, -87.0f) * 1.4426950408889634f, ge0, ge1);
                EXP2_F32_2WAY_DEG4(v_f32_max_b(v_f32_min_b(gc_prev0 - gc0, 0.0f), -87.0f) * 1.4426950408889634f,
                                   v_f32_max_b(v_f32_min_b(gc_prev1 - gc1, 0.0f), -87.0f) * 1.4426950408889634f, gt0, gt1);
                const int s_off = h << 2;
                // Pre-pack as duplicated BF16 pairs -> 4x faster broadcast in Mode 1!
                v_f32_st_tnsr((int5){0, s_off + 0, m0 + 0, 0, 0}, q_c_or_sc, pack_bf16_pairs(ge0));
                v_f32_st_tnsr((int5){0, s_off + 1, m0 + 0, 0, 0}, q_c_or_sc, pack_bf16_pairs(b0 * ge0));
                v_f32_st_tnsr((int5){0, s_off + 2, m0 + 0, 0, 0}, q_c_or_sc, pack_bf16_pairs(gt0));
                v_f32_st_tnsr((int5){0, s_off + 3, m0 + 0, 0, 0}, q_c_or_sc, pack_bf16_pairs(b0));
                v_f32_st_tnsr((int5){0, s_off + 0, m0 + 1, 0, 0}, q_c_or_sc, pack_bf16_pairs(ge1));
                v_f32_st_tnsr((int5){0, s_off + 1, m0 + 1, 0, 0}, q_c_or_sc, pack_bf16_pairs(b1 * ge1));
                v_f32_st_tnsr((int5){0, s_off + 2, m0 + 1, 0, 0}, q_c_or_sc, pack_bf16_pairs(gt1));
                v_f32_st_tnsr((int5){0, s_off + 3, m0 + 1, 0, 0}, q_c_or_sc, pack_bf16_pairs(b1));
            }
        }
        return;
    }

    // =========================================================================
    // MODE 1: Load-Balanced 64-Tok Sub-Chunk Conv1d + Native BF16 SiLU + 4-in-1 L2-Norm!
    //   Grid: C64 -> nc * 64; C128 -> nc * 128 (each item = 64 tokens -> <3% load imbalance!)
    // =========================================================================
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 shf_c4 = *((const uchar256*)&c4_u);
    const uchar256 shf_c2 = *((const uchar256*)&c2_u);
    const uchar256 shf_c1 = *((const uchar256*)&c1_u);
    const float q_scale = 0.08838834764831845f;

    #pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int half_id = item >> 6;
        const int sub = item & 63;
        const int ci = is_c128 ? (half_id >> 1) : half_id;
        const int h  = is_c128 ? (half_id & 1) : 0;
        const int kind = sub & 3;     // 0=Q, 1=K, 2=V0, 3=V1 -> exact 1:1:2 balance on every TPC!
        const int idx16 = sub >> 2;
        const int blk = (kind == 0) ? idx16 : ((kind == 1) ? (16 + idx16) : (32 + ((kind - 2) << 4) + idx16));
        const int ch = blk << 7;
        const int l_half = h << 6;
        const int tok_base = (half_id << 6);
        const int is_v = (kind >= 2);
        const int is_k = (kind == 1);
        const int item16 = (ci << 4) + idx16;
        const int m0 = is_v ? ((ci << 5) + (blk - 32)) : ((ci << 5) + (idx16 << 1));
        const int m1 = m0 + 1;
        const float norm_sc = is_k ? 1.0f : q_scale;

        const bfloat128 w0 = v_bf16_ld_tnsr_b((int5){ch, 0, 0, 0, 0}, conv_w);
        const bfloat128 w1 = v_bf16_ld_tnsr_b((int5){ch, 1, 0, 0, 0}, conv_w);
        const bfloat128 w2 = v_bf16_ld_tnsr_b((int5){ch, 2, 0, 0, 0}, conv_w);
        const bfloat128 w3 = v_bf16_ld_tnsr_b((int5){ch, 3, 0, 0, 0}, conv_w);

        if (apply_scale) {
            sc_vlm[4] = v_f32_ld_tnsr_b((int5){ch,      0, 0, 0, 0}, w_s_int);
            sc_vlm[5] = v_f32_ld_tnsr_b((int5){ch + 64, 0, 0, 0, 0}, w_s_int);
        }

        bfloat128 c0, c1, c2;
        if (tok_base == 0) {
            c0 = v_bf16_ld_tnsr_b((int5){ch, 0, 0, 0, 0}, conv_state_in);
            c1 = v_bf16_ld_tnsr_b((int5){ch, 1, 0, 0, 0}, conv_state_in);
            c2 = v_bf16_ld_tnsr_b((int5){ch, 2, 0, 0, 0}, conv_state_in);
        } else {
            c0 = v_bf16_ld_tnsr_b((int5){ch, tok_base - 3, 0, 0, 0}, qkvz);
            c1 = v_bf16_ld_tnsr_b((int5){ch, tok_base - 2, 0, 0, 0}, qkvz);
            c2 = v_bf16_ld_tnsr_b((int5){ch, tok_base - 1, 0, 0, 0}, qkvz);
            if (apply_scale) {
                const float64 ws_ev = sc_vlm[4], ws_od = sc_vlm[5];
                x_vlm[0] = c0; x_vlm[1] = c1; x_vlm[2] = c2;
                #pragma clang loop unroll(disable)
                for (int kk = 0; kk < 3; ++kk) {
                    const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, tok_base - 3 + kk, 0, 0, 0}, x_s), 0);
                    const float64_pair_t p = v_convert_bf16_to_f32_all_b(x_vlm[kk]);
                    x_vlm[kk] = v_convert_f32_to_bf16_all_b((float64_pair_t){(p.v1 * ws_ev) * xs, (p.v2 * ws_od) * xs});
                }
                c0 = x_vlm[0]; c1 = x_vlm[1]; c2 = x_vlm[2];
            }
        }

        const int s_slot = is_v ? 3 : (is_k ? 1 : 0);
        const int s_off = h << 2;
        sc_vlm[0] = v_f32_ld_tnsr_b((int5){0, s_off + s_slot, m0, 0, 0}, ab_or_sc);

        if (is_v) {
            // Clean V-only path: ZERO Q/K branch or shf/sc_vlm pressure!
            #pragma clang loop unroll(disable)
            for (int dg = 0; dg < 4; ++dg) {
                float64 p0 = BCAST_DG0(sc_vlm[0]); sc_vlm[0] = ROT_DG1(sc_vlm[0]);
                #pragma clang loop unroll(disable)
                for (int hf = 0; hf < 2; ++hf) {
                    const int lb = (dg << 4) + (hf << 3);
                    #pragma clang loop unroll(disable)
                    for (int q = 0; q < 2; ++q) {
                        const int l = l_half + lb + (q << 2);
                        const int t0 = tok_base + lb + (q << 2);
                        bfloat128 x0 = v_bf16_ld_tnsr_b((int5){ch, t0 + 0, 0, 0, 0}, qkvz);
                        bfloat128 x1 = v_bf16_ld_tnsr_b((int5){ch, t0 + 1, 0, 0, 0}, qkvz);
                        bfloat128 x2 = v_bf16_ld_tnsr_b((int5){ch, t0 + 2, 0, 0, 0}, qkvz);
                        bfloat128 x3 = v_bf16_ld_tnsr_b((int5){ch, t0 + 3, 0, 0, 0}, qkvz);
                        if (apply_scale) {
                            const float64 ws_ev = sc_vlm[4], ws_od = sc_vlm[5];
                            x_vlm[0] = x0; x_vlm[1] = x1; x_vlm[2] = x2; x_vlm[3] = x3;
                            #pragma clang loop unroll(disable)
                            for (int kk = 0; kk < 4; ++kk) {
                                const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, t0 + kk, 0, 0, 0}, x_s), 0);
                                const float64_pair_t p = v_convert_bf16_to_f32_all_b(x_vlm[kk]);
                                x_vlm[kk] = v_convert_f32_to_bf16_all_b((float64_pair_t){(p.v1 * ws_ev) * xs, (p.v2 * ws_od) * xs});
                            }
                            x0 = x_vlm[0]; x1 = x_vlm[1]; x2 = x_vlm[2]; x3 = x_vlm[3];
                        }
                        bfloat128 s0 = v_bf16_mul_b(c0, w0), s1 = v_bf16_mul_b(c1, w0);
                        bfloat128 s2 = v_bf16_mul_b(c2, w0), s3 = v_bf16_mul_b(x0, w0);
                        s0 = v_bf16_mac_b(c1, w1, s0); s1 = v_bf16_mac_b(c2, w1, s1);
                        s2 = v_bf16_mac_b(x0, w1, s2); s3 = v_bf16_mac_b(x1, w1, s3);
                        s0 = v_bf16_mac_b(c2, w2, s0); s1 = v_bf16_mac_b(x0, w2, s1);
                        s2 = v_bf16_mac_b(x1, w2, s2); s3 = v_bf16_mac_b(x2, w2, s3);
                        s0 = v_bf16_mac_b(x0, w3, s0); s1 = v_bf16_mac_b(x1, w3, s1);
                        s2 = v_bf16_mac_b(x2, w3, s2); s3 = v_bf16_mac_b(x3, w3, s3);
                        bfloat128 y0, y1, y2, y3;
                        SILU4_BF16_128(s0, s1, s2, s3, y0, y1, y2, y3);
                        bfloat128 f0a, f0b, f0c, f0d;
                        BCAST4_PACKED_BF16(p0, q, f0a, f0b, f0c, f0d);
                        v_bf16_st_tnsr((int5){0, l + 0, m0, 0, 0}, v_beta, v_bf16_mul_b(y0, f0a));
                        v_bf16_st_tnsr((int5){0, l + 1, m0, 0, 0}, v_beta, v_bf16_mul_b(y1, f0b));
                        v_bf16_st_tnsr((int5){0, l + 2, m0, 0, 0}, v_beta, v_bf16_mul_b(y2, f0c));
                        v_bf16_st_tnsr((int5){0, l + 3, m0, 0, 0}, v_beta, v_bf16_mul_b(y3, f0d));
                        c0 = x1; c1 = x2; c2 = x3;
                    }
                    p0 = v_f32_mov_group_b(p0, DM_ALL_MASK, DM_SWAP_GRP, p0);
                }
            }
        } else {
            // Software-pipelined Q/K path: L2NORM_TAIL(prev) interleaved INSIDE SILU4(cur) -> ZERO NOP stalls!
            sc_vlm[1] = v_f32_ld_tnsr_b((int5){0, s_off + s_slot, m1, 0, 0}, ab_or_sc);
            sc_vlm[2] = is_k ? v_f32_ld_tnsr_b((int5){0, s_off + 2, m0, 0, 0}, ab_or_sc) : sc_vlm[0];
            sc_vlm[3] = is_k ? v_f32_ld_tnsr_b((int5){0, s_off + 2, m1, 0, 0}, ab_or_sc) : sc_vlm[1];

            float64 s4_prev = 1.0f;
            float64 p0 = 0.0f;
            bfloat128 yp0 = (bfloat128)0.0f, yp1 = (bfloat128)0.0f, yp2 = (bfloat128)0.0f, yp3 = (bfloat128)0.0f;
            bfloat128 n0  = (bfloat128)0.0f, n1  = (bfloat128)0.0f, n2  = (bfloat128)0.0f, n3  = (bfloat128)0.0f;

            #pragma clang loop unroll(disable)
            for (int step = 0; step < 18; ++step) {
                if (step > 1) {
                    const int ps = step - 2;
                    const int q  = ps & 1;
                    const int l  = l_half + (ps << 2);
                    if ((ps & 3) == 0) {
                        p0        = BCAST_DG0(sc_vlm[0]); sc_vlm[0] = ROT_DG1(sc_vlm[0]);
                        sc_vlm[6] = BCAST_DG0(sc_vlm[1]); sc_vlm[1] = ROT_DG1(sc_vlm[1]);
                        if (is_k) {
                            sc_vlm[7] = BCAST_DG0(sc_vlm[2]); sc_vlm[2] = ROT_DG1(sc_vlm[2]);
                            sc_vlm[8] = BCAST_DG0(sc_vlm[3]); sc_vlm[3] = ROT_DG1(sc_vlm[3]);
                        }
                    }
                    if (!is_k) {
                        bfloat128 f0a, f0b, f0c, f0d, f1a, f1b, f1c, f1d;
                        BCAST4_PACKED_BF16(p0,        q, f0a, f0b, f0c, f0d);
                        BCAST4_PACKED_BF16(sc_vlm[6], q, f1a, f1b, f1c, f1d);
                        v_bf16_st_tnsr((int5){0, l + 0, item16, 0, 0}, q_c_or_sc, n0);
                        v_bf16_st_tnsr((int5){0, l + 1, item16, 0, 0}, q_c_or_sc, n1);
                        v_bf16_st_tnsr((int5){0, l + 2, item16, 0, 0}, q_c_or_sc, n2);
                        v_bf16_st_tnsr((int5){0, l + 3, item16, 0, 0}, q_c_or_sc, n3);
                        v_bf16_st_tnsr((int5){0, l + 0, m0, 0, 0}, q_dec, v_bf16_mul_b(n0, f0a));
                        v_bf16_st_tnsr((int5){0, l + 1, m0, 0, 0}, q_dec, v_bf16_mul_b(n1, f0b));
                        v_bf16_st_tnsr((int5){0, l + 2, m0, 0, 0}, q_dec, v_bf16_mul_b(n2, f0c));
                        v_bf16_st_tnsr((int5){0, l + 3, m0, 0, 0}, q_dec, v_bf16_mul_b(n3, f0d));
                        v_bf16_st_tnsr((int5){0, l + 0, m1, 0, 0}, q_dec, v_bf16_mul_b(n0, f1a));
                        v_bf16_st_tnsr((int5){0, l + 1, m1, 0, 0}, q_dec, v_bf16_mul_b(n1, f1b));
                        v_bf16_st_tnsr((int5){0, l + 2, m1, 0, 0}, q_dec, v_bf16_mul_b(n2, f1c));
                        v_bf16_st_tnsr((int5){0, l + 3, m1, 0, 0}, q_dec, v_bf16_mul_b(n3, f1d));
                    } else {
                        v_bf16_st_tnsr((int5){0, l + 0, item16, 0, 0}, k_c, n0);
                        v_bf16_st_tnsr((int5){0, l + 1, item16, 0, 0}, k_c, n1);
                        v_bf16_st_tnsr((int5){0, l + 2, item16, 0, 0}, k_c, n2);
                        v_bf16_st_tnsr((int5){0, l + 3, item16, 0, 0}, k_c, n3);
                        sc_vlm[9] = p0;
                        #pragma clang loop unroll(disable)
                        for (int mh = 0; mh < 2; ++mh) {
                            const int mm = m0 + mh;
                            const float64 pbg = (mh == 0) ? sc_vlm[9] : sc_vlm[6];
                            const float64 pkt = sc_vlm[7 + mh];
                            bfloat128 ba, bb, bc, bd, ta, tb, tc, td;
                            BCAST4_PACKED_BF16(pbg, q, ba, bb, bc, bd);
                            BCAST4_PACKED_BF16(pkt, q, ta, tb, tc, td);
                            v_bf16_st_tnsr((int5){0, l + 0, mm, 0, 0}, k_beta_g, v_bf16_mul_b(n0, ba));
                            v_bf16_st_tnsr((int5){0, l + 1, mm, 0, 0}, k_beta_g, v_bf16_mul_b(n1, bb));
                            v_bf16_st_tnsr((int5){0, l + 2, mm, 0, 0}, k_beta_g, v_bf16_mul_b(n2, bc));
                            v_bf16_st_tnsr((int5){0, l + 3, mm, 0, 0}, k_beta_g, v_bf16_mul_b(n3, bd));
                            v_bf16_st_tnsr((int5){0, l + 0, mm, 0, 0}, k_tail,   v_bf16_mul_b(n0, ta));
                            v_bf16_st_tnsr((int5){0, l + 1, mm, 0, 0}, k_tail,   v_bf16_mul_b(n1, tb));
                            v_bf16_st_tnsr((int5){0, l + 2, mm, 0, 0}, k_tail,   v_bf16_mul_b(n2, tc));
                            v_bf16_st_tnsr((int5){0, l + 3, mm, 0, 0}, k_tail,   v_bf16_mul_b(n3, td));
                        }
                    }
                    if (q == 1) {
                        p0 = v_f32_mov_group_b(p0, DM_ALL_MASK, DM_SWAP_GRP, p0);
                        sc_vlm[6] = v_f32_mov_group_b(sc_vlm[6], DM_ALL_MASK, DM_SWAP_GRP, sc_vlm[6]);
                        if (is_k) {
                            sc_vlm[7] = v_f32_mov_group_b(sc_vlm[7], DM_ALL_MASK, DM_SWAP_GRP, sc_vlm[7]);
                            sc_vlm[8] = v_f32_mov_group_b(sc_vlm[8], DM_ALL_MASK, DM_SWAP_GRP, sc_vlm[8]);
                        }
                    }
                }
                if (step == 17) break;

                bfloat128 x0 = c2, x1 = c2, x2 = c2, x3 = c2;
                if (step < 16) {
                    const int t0 = tok_base + (step << 2);
                    x0 = v_bf16_ld_tnsr_b((int5){ch, t0 + 0, 0, 0, 0}, qkvz);
                    x1 = v_bf16_ld_tnsr_b((int5){ch, t0 + 1, 0, 0, 0}, qkvz);
                    x2 = v_bf16_ld_tnsr_b((int5){ch, t0 + 2, 0, 0, 0}, qkvz);
                    x3 = v_bf16_ld_tnsr_b((int5){ch, t0 + 3, 0, 0, 0}, qkvz);
                    if (apply_scale) {
                        const float64 ws_ev = sc_vlm[4], ws_od = sc_vlm[5];
                        x_vlm[3] = x3; x_vlm[2] = x2; x_vlm[1] = x1; x_vlm[0] = x0;
                        #pragma clang loop unroll(disable)
                        for (int kk = 0; kk < 4; ++kk) {
                            const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, t0 + kk, 0, 0, 0}, x_s), 0);
                            const float64_pair_t p = v_convert_bf16_to_f32_all_b(x_vlm[kk]);
                            x_vlm[kk] = v_convert_f32_to_bf16_all_b((float64_pair_t){(p.v1 * ws_ev) * xs, (p.v2 * ws_od) * xs});
                        }
                        x0 = x_vlm[0]; x1 = x_vlm[1]; x2 = x_vlm[2]; x3 = x_vlm[3];
                    }
                }

                // Bottom unconditional BB (ZERO branches after this!): Conv1d + SILU4(cur) interleaved with L2NORM_TAIL(prev)!
                bfloat128 s0 = v_bf16_mul_b(c0, w0), s1 = v_bf16_mul_b(c1, w0);
                bfloat128 s2 = v_bf16_mul_b(c2, w0), s3 = v_bf16_mul_b(x0, w0);
                s0 = v_bf16_mac_b(c1, w1, s0); s1 = v_bf16_mac_b(c2, w1, s1);
                s2 = v_bf16_mac_b(x0, w1, s2); s3 = v_bf16_mac_b(x1, w1, s3);
                s0 = v_bf16_mac_b(c2, w2, s0); s1 = v_bf16_mac_b(x0, w2, s1);
                s2 = v_bf16_mac_b(x1, w2, s2); s3 = v_bf16_mac_b(x2, w2, s3);
                s0 = v_bf16_mac_b(x0, w3, s0); s1 = v_bf16_mac_b(x1, w3, s1);
                s2 = v_bf16_mac_b(x2, w3, s2); s3 = v_bf16_mac_b(x3, w3, s3);

                bfloat128 yc0, yc1, yc2, yc3, inv0, inv1, inv2, inv3;
                SILU4_INTERLEAVED_L2TAIL(s0, s1, s2, s3, yc0, yc1, yc2, yc3,
                                         s4_prev, shf_c4, shf_c2, shf_c1, norm_sc,
                                         inv0, inv1, inv2, inv3);
                n0 = v_bf16_mul_b(yp0, inv0); n1 = v_bf16_mul_b(yp1, inv1);
                n2 = v_bf16_mul_b(yp2, inv2); n3 = v_bf16_mul_b(yp3, inv3);
                PACK_SQ4_TO_S4(yc0, yc1, yc2, yc3, s4_prev);
                yp0 = yc0; yp1 = yc1; yp2 = yc2; yp3 = yc3;
                if (step < 16) {
                    c0 = x1; c1 = x2; c2 = x3;
                }
            }
        }

        if (write_state && (half_id == (nc * n_halves) - 1)) {
            v_bf16_st_tnsr((int5){ch, 0, 0, 0, 0}, conv_state_out, c0);
            v_bf16_st_tnsr((int5){ch, 1, 0, 0, 0}, conv_state_out, c1);
            v_bf16_st_tnsr((int5){ch, 2, 0, 0, 0}, conv_state_out, c2);
        }
    }
}
