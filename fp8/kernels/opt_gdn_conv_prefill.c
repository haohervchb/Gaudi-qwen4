// SPDX-License-Identifier: Apache-2.0
// Phase 6A R&D (v7): ZERO-SPILL, <24 KiB, Unified VLM-Pipelined GDN Prefill Conv1d + SiLU + L2-Norm!
// Key v7 Wins:
//   - Unified apply_scale==0/1 path (loads 1.0f into sc_vlm[4] when !apply_scale) -> cuts .text in HALF (<24 KiB)!
//   - Stores pipelined py0..py3 in 1 KiB VLM py_vlm[4] -> ZERO VRF spills inside Q/K SILU4_INTERLEAVED_L2TAIL!
//   - Hoists Prologue (step 0) and Epilogue (step 15) out of Q/K loop -> clean 15-step inner loop!
//   - Vector 64-wide 1D x_s load + hoisted w_s_int folded into conv weights w_vlm[0..3]!
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 sc_vlm[10];   // 2.5 KiB VLM: rotated/broadcast scale vectors
__local__ bfloat128 w_vlm[4];   // 1.0 KiB VLM: pre-scaled conv weights w0..w3
__local__ bfloat128 py_vlm[4];  // 1.0 KiB VLM: pipelined prev-step y0..y3 (eliminates ALL VRF spills!)

#define BCAST_DG0(v) v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, (v))
#define ROT_DG1(v)   v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, (v))

static inline float64 pack_bf16_pairs(float64 d) {
    const bfloat128 b = convert_float128_to_bfloat128((float128){d, d}, SW_RHNE);
    return *((const float64*)&b);
}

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
    _s4 = v_f32_mov_dual_group_all_b(_s3, DM_ALL_MASK, 0, 0, 0, 3, MkWrA(0,0,0,3), _s4);         \
    (S4_OUT) = _s4;                                                                              \
} while (0)

#define SILU4_INTERLEAVED_L2TAIL(x0, x1, x2, x3, o0, o1, o2, o3, S4_IN, C4, C2, C1, SCALE, I0, I1, I2, I3) do { \
    const bfloat128 _cmin = (bfloat128)(-80.0f), _cmax = (bfloat128)80.0f;                       \
    const bfloat128 _cml2 = (bfloat128)(-1.44269504f);                                           \
    const bfloat128 _cp2  = (bfloat128)0.2402265f, _cp1 = (bfloat128)0.6931472f;                 \
    const bfloat128 _c1   = (bfloat128)1.0f, _c2 = (bfloat128)2.0f;                              \
    const short128 _cmag  = (short128)0x7ef0;                                                    \
    float64 _s4 = (S4_IN), _t4 = 0.0f;                                                           \
    bfloat128 _z0 = v_bf16_min_b(v_bf16_max_b((x0), _cmin), _cmax);                              \
    bfloat128 _z1 = v_bf16_min_b(v_bf16_max_b((x1), _cmin), _cmax);                              \
    bfloat128 _z2 = v_bf16_min_b(v_bf16_max_b((x2), _cmin), _cmax);                              \
    bfloat128 _z3 = v_bf16_min_b(v_bf16_max_b((x3), _cmin), _cmax);                              \
    _s4 += v_f32_mov_group_b(_s4, DM_ALL_MASK, DM_SWAP_GRP, _t4);                                \
    bfloat128 _t0 = v_bf16_mul_b(_z0, _cml2), _t1 = v_bf16_mul_b(_z1, _cml2);                    \
    bfloat128 _t2 = v_bf16_mul_b(_z2, _cml2), _t3 = v_bf16_mul_b(_z3, _cml2);                    \
    _t4 = v_f32_shuffle_b(_s4, (C4), 0, _t4); _s4 += _t4;                                        \
    short128 _n0 = v_convert_bf16_to_i16_b(_t0, SW_RHNE);                                        \
    short128 _n1 = v_convert_bf16_to_i16_b(_t1, SW_RHNE);                                        \
    short128 _n2 = v_convert_bf16_to_i16_b(_t2, SW_RHNE);                                        \
    short128 _n3 = v_convert_bf16_to_i16_b(_t3, SW_RHNE);                                        \
    _t4 = v_f32_shuffle_b(_s4, (C2), 0, _t4); _s4 += _t4;                                        \
    bfloat128 _f0 = v_bf16_sub_b(_t0, v_convert_i16_to_bf16_b(_n0, 0));                          \
    bfloat128 _f1 = v_bf16_sub_b(_t1, v_convert_i16_to_bf16_b(_n1, 0));                          \
    bfloat128 _f2 = v_bf16_sub_b(_t2, v_convert_i16_to_bf16_b(_n2, 0));                          \
    bfloat128 _f3 = v_bf16_sub_b(_t3, v_convert_i16_to_bf16_b(_n3, 0));                          \
    _t4 = v_f32_shuffle_b(_s4, (C1), 0, _t4); _s4 += _t4;                                        \
    bfloat128 _p0 = v_bf16_mac_b(_f0, _cp2, _cp1), _p1 = v_bf16_mac_b(_f1, _cp2, _cp1);          \
    bfloat128 _p2 = v_bf16_mac_b(_f2, _cp2, _cp1), _p3 = v_bf16_mac_b(_f3, _cp2, _cp1);          \
    const float64 _v4 = _s4 + 1.0e-6f;                                                           \
    _p0 = v_bf16_mac_b(_p0, _f0, _c1); _p1 = v_bf16_mac_b(_p1, _f1, _c1);                        \
    _p2 = v_bf16_mac_b(_p2, _f2, _c1); _p3 = v_bf16_mac_b(_p3, _f3, _c1);                        \
    const int64 _i4 = 0x5f375a86 - (*((const int64*)&_v4) >> 1);                                 \
    float64 _g4 = *((const float64*)&_i4);                                                       \
    short128 _e0 = *((const short128*)&_p0) + (_n0 << 7);                                        \
    short128 _e1 = *((const short128*)&_p1) + (_n1 << 7);                                        \
    short128 _e2 = *((const short128*)&_p2) + (_n2 << 7);                                        \
    short128 _e3 = *((const short128*)&_p3) + (_n3 << 7);                                        \
    const float64 _h4 = 0.5f * _v4;                                                              \
    bfloat128 _d0 = v_bf16_add_b(_c1, *((const bfloat128*)&_e0));                                \
    bfloat128 _d1 = v_bf16_add_b(_c1, *((const bfloat128*)&_e1));                                \
    bfloat128 _d2 = v_bf16_add_b(_c1, *((const bfloat128*)&_e2));                                \
    bfloat128 _d3 = v_bf16_add_b(_c1, *((const bfloat128*)&_e3));                                \
    _g4 = _g4 * (1.5f - _h4 * _g4 * _g4);                                                        \
    short128 _r0i = _cmag - *((const short128*)&_d0);                                            \
    short128 _r1i = _cmag - *((const short128*)&_d1);                                            \
    short128 _r2i = _cmag - *((const short128*)&_d2);                                            \
    short128 _r3i = _cmag - *((const short128*)&_d3);                                            \
    bfloat128 _r0 = *((const bfloat128*)&_r0i), _r1 = *((const bfloat128*)&_r1i);                \
    bfloat128 _r2 = *((const bfloat128*)&_r2i), _r3 = *((const bfloat128*)&_r3i);                \
    _g4 = _g4 * (1.5f - _h4 * _g4 * _g4);                                                        \
    _r0 = v_bf16_mul_b(_r0, v_bf16_sub_b(_c2, v_bf16_mul_b(_d0, _r0)));                          \
    _r1 = v_bf16_mul_b(_r1, v_bf16_sub_b(_c2, v_bf16_mul_b(_d1, _r1)));                          \
    _r2 = v_bf16_mul_b(_r2, v_bf16_sub_b(_c2, v_bf16_mul_b(_d2, _r2)));                          \
    _r3 = v_bf16_mul_b(_r3, v_bf16_sub_b(_c2, v_bf16_mul_b(_d3, _r3)));                          \
    const float64 _ip = pack_bf16_pairs(_g4 * (SCALE));                                          \
    (o0) = v_bf16_mul_b((x0), _r0); (o1) = v_bf16_mul_b((x1), _r1);                              \
    (o2) = v_bf16_mul_b((x2), _r2); (o3) = v_bf16_mul_b((x3), _r3);                              \
    (I0) = as_bfloat128(v_f32_mov_dual_group_all_b(_ip, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, _ip));\
    (I1) = as_bfloat128(v_f32_mov_dual_group_all_b(_ip, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, _ip));\
    (I2) = as_bfloat128(v_f32_mov_dual_group_all_b(_ip, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, _ip));\
    (I3) = as_bfloat128(v_f32_mov_dual_group_all_b(_ip, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, _ip));\
} while (0)

#define FINISH_L2TAIL_ONLY(S4_IN, C4, C2, C1, SCALE, I0, I1, I2, I3) do {                        \
    float64 _s4 = (S4_IN), _t4 = 0.0f;                                                           \
    _s4 += v_f32_mov_group_b(_s4, DM_ALL_MASK, DM_SWAP_GRP, _t4);                                \
    _t4 = v_f32_shuffle_b(_s4, (C4), 0, _t4); _s4 += _t4;                                        \
    _t4 = v_f32_shuffle_b(_s4, (C2), 0, _t4); _s4 += _t4;                                        \
    _t4 = v_f32_shuffle_b(_s4, (C1), 0, _t4); _s4 += _t4;                                        \
    const float64 _v4 = _s4 + 1.0e-6f;                                                           \
    const int64 _i4 = 0x5f375a86 - (*((const int64*)&_v4) >> 1);                                 \
    float64 _g4 = *((const float64*)&_i4);                                                       \
    const float64 _h4 = 0.5f * _v4;                                                              \
    _g4 = _g4 * (1.5f - _h4 * _g4 * _g4);                                                        \
    _g4 = _g4 * (1.5f - _h4 * _g4 * _g4);                                                        \
    const float64 _ip = pack_bf16_pairs(_g4 * (SCALE));                                          \
    (I0) = as_bfloat128(v_f32_mov_dual_group_all_b(_ip, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, _ip));\
    (I1) = as_bfloat128(v_f32_mov_dual_group_all_b(_ip, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, _ip));\
    (I2) = as_bfloat128(v_f32_mov_dual_group_all_b(_ip, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, _ip));\
    (I3) = as_bfloat128(v_f32_mov_dual_group_all_b(_ip, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, _ip));\
} while (0)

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

#define CONV4_VLM(c0, c1, c2, x0, x1, x2, x3, s0, s1, s2, s3) do {                               \
    const bfloat128 _w0 = w_vlm[0], _w1 = w_vlm[1], _w2 = w_vlm[2], _w3 = w_vlm[3];              \
    (s0) = v_bf16_mul_b((c0), _w0); (s1) = v_bf16_mul_b((c1), _w0);                              \
    (s2) = v_bf16_mul_b((c2), _w0); (s3) = v_bf16_mul_b((x0), _w0);                              \
    (s0) = v_bf16_mac_b((c1), _w1, (s0)); (s1) = v_bf16_mac_b((c2), _w1, (s1));                  \
    (s2) = v_bf16_mac_b((x0), _w1, (s2)); (s3) = v_bf16_mac_b((x1), _w1, (s3));                  \
    (s0) = v_bf16_mac_b((c2), _w2, (s0)); (s1) = v_bf16_mac_b((x0), _w2, (s1));                  \
    (s2) = v_bf16_mac_b((x1), _w2, (s2)); (s3) = v_bf16_mac_b((x2), _w2, (s3));                  \
    (s0) = v_bf16_mac_b((x0), _w3, (s0)); (s1) = v_bf16_mac_b((x1), _w3, (s1));                  \
    (s2) = v_bf16_mac_b((x2), _w3, (s2)); (s3) = v_bf16_mac_b((x3), _w3, (s3));                  \
} while (0)

static inline void emit_qk_step(int is_k, int qp, int lp, int item16, int m0, int m1,
                                bfloat128 inv0, bfloat128 inv1, bfloat128 inv2, bfloat128 inv3,
                                tensor q_c_or_sc, tensor k_c, tensor k_beta_g, tensor q_dec, tensor k_tail) {
    const bfloat128 n0 = v_bf16_mul_b(py_vlm[0], inv0);
    const bfloat128 n1 = v_bf16_mul_b(py_vlm[1], inv1);
    const bfloat128 n2 = v_bf16_mul_b(py_vlm[2], inv2);
    const bfloat128 n3 = v_bf16_mul_b(py_vlm[3], inv3);
    bfloat128 f0a, f0b, f0c, f0d, f1a, f1b, f1c, f1d;
    BCAST4_PACKED_BF16(sc_vlm[5], qp, f0a, f0b, f0c, f0d);
    BCAST4_PACKED_BF16(sc_vlm[6], qp, f1a, f1b, f1c, f1d);
    if (is_k) {
        v_bf16_st_tnsr((int5){0, lp + 0, item16, 0, 0}, k_c, n0);
        v_bf16_st_tnsr((int5){0, lp + 1, item16, 0, 0}, k_c, n1);
        v_bf16_st_tnsr((int5){0, lp + 2, item16, 0, 0}, k_c, n2);
        v_bf16_st_tnsr((int5){0, lp + 3, item16, 0, 0}, k_c, n3);
        v_bf16_st_tnsr((int5){0, lp + 0, m0, 0, 0}, k_beta_g, v_bf16_mul_b(n0, f0a));
        v_bf16_st_tnsr((int5){0, lp + 1, m0, 0, 0}, k_beta_g, v_bf16_mul_b(n1, f0b));
        v_bf16_st_tnsr((int5){0, lp + 2, m0, 0, 0}, k_beta_g, v_bf16_mul_b(n2, f0c));
        v_bf16_st_tnsr((int5){0, lp + 3, m0, 0, 0}, k_beta_g, v_bf16_mul_b(n3, f0d));
        v_bf16_st_tnsr((int5){0, lp + 0, m1, 0, 0}, k_beta_g, v_bf16_mul_b(n0, f1a));
        v_bf16_st_tnsr((int5){0, lp + 1, m1, 0, 0}, k_beta_g, v_bf16_mul_b(n1, f1b));
        v_bf16_st_tnsr((int5){0, lp + 2, m1, 0, 0}, k_beta_g, v_bf16_mul_b(n2, f1c));
        v_bf16_st_tnsr((int5){0, lp + 3, m1, 0, 0}, k_beta_g, v_bf16_mul_b(n3, f1d));
        BCAST4_PACKED_BF16(sc_vlm[7], qp, f0a, f0b, f0c, f0d);
        BCAST4_PACKED_BF16(sc_vlm[8], qp, f1a, f1b, f1c, f1d);
        v_bf16_st_tnsr((int5){0, lp + 0, m0, 0, 0}, k_tail, v_bf16_mul_b(n0, f0a));
        v_bf16_st_tnsr((int5){0, lp + 1, m0, 0, 0}, k_tail, v_bf16_mul_b(n1, f0b));
        v_bf16_st_tnsr((int5){0, lp + 2, m0, 0, 0}, k_tail, v_bf16_mul_b(n2, f0c));
        v_bf16_st_tnsr((int5){0, lp + 3, m0, 0, 0}, k_tail, v_bf16_mul_b(n3, f0d));
        v_bf16_st_tnsr((int5){0, lp + 0, m1, 0, 0}, k_tail, v_bf16_mul_b(n0, f1a));
        v_bf16_st_tnsr((int5){0, lp + 1, m1, 0, 0}, k_tail, v_bf16_mul_b(n1, f1b));
        v_bf16_st_tnsr((int5){0, lp + 2, m1, 0, 0}, k_tail, v_bf16_mul_b(n2, f1c));
        v_bf16_st_tnsr((int5){0, lp + 3, m1, 0, 0}, k_tail, v_bf16_mul_b(n3, f1d));
    } else {
        v_bf16_st_tnsr((int5){0, lp + 0, item16, 0, 0}, q_c_or_sc, n0);
        v_bf16_st_tnsr((int5){0, lp + 1, item16, 0, 0}, q_c_or_sc, n1);
        v_bf16_st_tnsr((int5){0, lp + 2, item16, 0, 0}, q_c_or_sc, n2);
        v_bf16_st_tnsr((int5){0, lp + 3, item16, 0, 0}, q_c_or_sc, n3);
        v_bf16_st_tnsr((int5){0, lp + 0, m0, 0, 0}, q_dec, v_bf16_mul_b(n0, f0a));
        v_bf16_st_tnsr((int5){0, lp + 1, m0, 0, 0}, q_dec, v_bf16_mul_b(n1, f0b));
        v_bf16_st_tnsr((int5){0, lp + 2, m0, 0, 0}, q_dec, v_bf16_mul_b(n2, f0c));
        v_bf16_st_tnsr((int5){0, lp + 3, m0, 0, 0}, q_dec, v_bf16_mul_b(n3, f0d));
        v_bf16_st_tnsr((int5){0, lp + 0, m1, 0, 0}, q_dec, v_bf16_mul_b(n0, f1a));
        v_bf16_st_tnsr((int5){0, lp + 1, m1, 0, 0}, q_dec, v_bf16_mul_b(n1, f1b));
        v_bf16_st_tnsr((int5){0, lp + 2, m1, 0, 0}, q_dec, v_bf16_mul_b(n2, f1c));
        v_bf16_st_tnsr((int5){0, lp + 3, m1, 0, 0}, q_dec, v_bf16_mul_b(n3, f1d));
    }
}

void main(tensor qkvz, tensor ab_or_sc, tensor conv_state_in, tensor conv_state_out,
          tensor conv_w, tensor neg_exp_A, tensor dt_bias, tensor x_s,
          tensor w_s_int, tensor q_c_or_sc, tensor k_c, tensor v_beta,
          tensor k_beta_g, tensor q_dec, tensor k_tail, tensor gb_cum,
          int nc, int flags, int write_state) {
    (void)neg_exp_A; (void)dt_bias; (void)gb_cum;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int apply_scale = flags & 1;
    const int is_c128 = (flags >> 2) & 1;

    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8 = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 shf_c4 = *((const uchar256*)&c4_u);
    const uchar256 shf_c2 = *((const uchar256*)&c2_u);
    const uchar256 shf_c1 = *((const uchar256*)&c1_u);
    const float q_scale = 0.08838834764831845f;
    const float64 one_packed = pack_bf16_pairs((float64)1.0f);

    #pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int half_id = item >> 6;
        const int sub = item & 63;
        const int ci = is_c128 ? (half_id >> 1) : half_id;
        const int h  = is_c128 ? (half_id & 1) : 0;
        const int kind = sub & 3;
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

        bfloat128 w0 = v_bf16_ld_tnsr_b((int5){ch, 0, 0, 0, 0}, conv_w);
        bfloat128 w1 = v_bf16_ld_tnsr_b((int5){ch, 1, 0, 0, 0}, conv_w);
        bfloat128 w2 = v_bf16_ld_tnsr_b((int5){ch, 2, 0, 0, 0}, conv_w);
        bfloat128 w3 = v_bf16_ld_tnsr_b((int5){ch, 3, 0, 0, 0}, conv_w);

        bfloat128 c0, c1, c2;
        if (tok_base == 0) {
            c0 = v_bf16_ld_tnsr_b((int5){ch, 0, 0, 0, 0}, conv_state_in);
            c1 = v_bf16_ld_tnsr_b((int5){ch, 1, 0, 0, 0}, conv_state_in);
            c2 = v_bf16_ld_tnsr_b((int5){ch, 2, 0, 0, 0}, conv_state_in);
        } else {
            c0 = v_bf16_ld_tnsr_b((int5){ch, tok_base - 3, 0, 0, 0}, qkvz);
            c1 = v_bf16_ld_tnsr_b((int5){ch, tok_base - 2, 0, 0, 0}, qkvz);
            c2 = v_bf16_ld_tnsr_b((int5){ch, tok_base - 1, 0, 0, 0}, qkvz);
        }

        if (apply_scale) {
            const float64 ws_lo = v_f32_ld_tnsr_b((int5){ch,      0, 0, 0, 0}, w_s_int);
            const float64 ws_hi = v_f32_ld_tnsr_b((int5){ch + 64, 0, 0, 0, 0}, w_s_int);
            const bfloat128 ws_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){ws_lo, ws_hi});
            w0 = v_bf16_mul_b(w0, ws_bf); w1 = v_bf16_mul_b(w1, ws_bf);
            w2 = v_bf16_mul_b(w2, ws_bf); w3 = v_bf16_mul_b(w3, ws_bf);
            sc_vlm[4] = pack_bf16_pairs(v_f32_ld_tnsr_b((int5){tok_base, 0, 0, 0, 0}, x_s));
            if (tok_base == 0) {
                const bfloat128 inv_ws = v_convert_f32_to_bf16_all_b((float64_pair_t){dm_rcp(ws_lo), dm_rcp(ws_hi)});
                c0 = v_bf16_mul_b(c0, inv_ws); c1 = v_bf16_mul_b(c1, inv_ws); c2 = v_bf16_mul_b(c2, inv_ws);
            } else {
                const float s0 = s_f32_ld_g((__global__ float*)gen_addr((int5){tok_base - 3, 0, 0, 0, 0}, x_s));
                const float s1 = s_f32_ld_g((__global__ float*)gen_addr((int5){tok_base - 2, 0, 0, 0, 0}, x_s));
                const float s2 = s_f32_ld_g((__global__ float*)gen_addr((int5){tok_base - 1, 0, 0, 0, 0}, x_s));
                c0 = v_bf16_mul_b(c0, (bfloat128)s0); c1 = v_bf16_mul_b(c1, (bfloat128)s1); c2 = v_bf16_mul_b(c2, (bfloat128)s2);
            }
        } else {
            sc_vlm[4] = one_packed;
        }
        w_vlm[0] = w0; w_vlm[1] = w1; w_vlm[2] = w2; w_vlm[3] = w3;

        const int s_slot = is_v ? 3 : (is_k ? 1 : 0);
        const int s_off = h << 2;
        sc_vlm[0] = v_f32_ld_tnsr_b((int5){0, s_off + s_slot, m0, 0, 0}, ab_or_sc);

        // =====================================================================
        // V BRANCH: ZERO-SPILL, ZERO-BRANCH Unified Hardware-Looped!
        // =====================================================================
        if (is_v) {
            #pragma clang loop unroll(disable)
            for (int dg = 0; dg < 4; ++dg) {
                float64 p0 = BCAST_DG0(sc_vlm[0]); sc_vlm[0] = ROT_DG1(sc_vlm[0]);
                float64 px = BCAST_DG0(sc_vlm[4]); sc_vlm[4] = ROT_DG1(sc_vlm[4]);
                #pragma clang loop unroll(disable)
                for (int hf = 0; hf < 2; ++hf) {
                    const int lb = (dg << 4) + (hf << 3);
                    #pragma clang loop unroll(disable)
                    for (int q = 0; q < 2; ++q) {
                        const int step = (lb >> 2) + q;
                        const int l  = l_half + (step << 2);
                        const int t0 = tok_base + (step << 2);
                        bfloat128 x0 = v_bf16_ld_tnsr_b((int5){ch, t0 + 0, 0, 0, 0}, qkvz);
                        bfloat128 x1 = v_bf16_ld_tnsr_b((int5){ch, t0 + 1, 0, 0, 0}, qkvz);
                        bfloat128 x2 = v_bf16_ld_tnsr_b((int5){ch, t0 + 2, 0, 0, 0}, qkvz);
                        bfloat128 x3 = v_bf16_ld_tnsr_b((int5){ch, t0 + 3, 0, 0, 0}, qkvz);
                        bfloat128 sx0, sx1, sx2, sx3;
                        BCAST4_PACKED_BF16(px, q, sx0, sx1, sx2, sx3);
                        x0 = v_bf16_mul_b(x0, sx0); x1 = v_bf16_mul_b(x1, sx1);
                        x2 = v_bf16_mul_b(x2, sx2); x3 = v_bf16_mul_b(x3, sx3);
                        bfloat128 s0, s1, s2, s3, y0, y1, y2, y3;
                        CONV4_VLM(c0, c1, c2, x0, x1, x2, x3, s0, s1, s2, s3);
                        c0 = x1; c1 = x2; c2 = x3;
                        SILU4_BF16_128(s0, s1, s2, s3, y0, y1, y2, y3);
                        bfloat128 f0a, f0b, f0c, f0d;
                        BCAST4_PACKED_BF16(p0, q, f0a, f0b, f0c, f0d);
                        v_bf16_st_tnsr((int5){0, l + 0, m0, 0, 0}, v_beta, v_bf16_mul_b(y0, f0a));
                        v_bf16_st_tnsr((int5){0, l + 1, m0, 0, 0}, v_beta, v_bf16_mul_b(y1, f0b));
                        v_bf16_st_tnsr((int5){0, l + 2, m0, 0, 0}, v_beta, v_bf16_mul_b(y2, f0c));
                        v_bf16_st_tnsr((int5){0, l + 3, m0, 0, 0}, v_beta, v_bf16_mul_b(y3, f0d));
                    }
                    p0 = v_f32_mov_group_b(p0, DM_ALL_MASK, DM_SWAP_GRP, p0);
                    px = v_f32_mov_group_b(px, DM_ALL_MASK, DM_SWAP_GRP, px);
                }
            }
        } else {
            // =================================================================
            // Q / K BRANCH (v7): ZERO-SPILL VLM-Pipelined Prologue + 15-Step Loop + Epilogue!
            // =================================================================
            sc_vlm[1] = v_f32_ld_tnsr_b((int5){0, s_off + s_slot, m1, 0, 0}, ab_or_sc);
            if (is_k) {
                sc_vlm[2] = v_f32_ld_tnsr_b((int5){0, s_off + 2, m0, 0, 0}, ab_or_sc);
                sc_vlm[3] = v_f32_ld_tnsr_b((int5){0, s_off + 2, m1, 0, 0}, ab_or_sc);
            }
            const float l2_scale = is_k ? 1.0f : q_scale;

            sc_vlm[5] = BCAST_DG0(sc_vlm[0]); sc_vlm[0] = ROT_DG1(sc_vlm[0]);
            sc_vlm[6] = BCAST_DG0(sc_vlm[1]); sc_vlm[1] = ROT_DG1(sc_vlm[1]);
            if (is_k) {
                sc_vlm[7] = BCAST_DG0(sc_vlm[2]); sc_vlm[2] = ROT_DG1(sc_vlm[2]);
                sc_vlm[8] = BCAST_DG0(sc_vlm[3]); sc_vlm[3] = ROT_DG1(sc_vlm[3]);
            }
            sc_vlm[9] = BCAST_DG0(sc_vlm[4]); sc_vlm[4] = ROT_DG1(sc_vlm[4]);

            // Prologue: step 0
            float64 prev_s4;
            {
                bfloat128 x0 = v_bf16_ld_tnsr_b((int5){ch, tok_base + 0, 0, 0, 0}, qkvz);
                bfloat128 x1 = v_bf16_ld_tnsr_b((int5){ch, tok_base + 1, 0, 0, 0}, qkvz);
                bfloat128 x2 = v_bf16_ld_tnsr_b((int5){ch, tok_base + 2, 0, 0, 0}, qkvz);
                bfloat128 x3 = v_bf16_ld_tnsr_b((int5){ch, tok_base + 3, 0, 0, 0}, qkvz);
                bfloat128 sx0, sx1, sx2, sx3;
                BCAST4_PACKED_BF16(sc_vlm[9], 0, sx0, sx1, sx2, sx3);
                x0 = v_bf16_mul_b(x0, sx0); x1 = v_bf16_mul_b(x1, sx1);
                x2 = v_bf16_mul_b(x2, sx2); x3 = v_bf16_mul_b(x3, sx3);
                bfloat128 s0, s1, s2, s3, py0, py1, py2, py3;
                CONV4_VLM(c0, c1, c2, x0, x1, x2, x3, s0, s1, s2, s3);
                c0 = x1; c1 = x2; c2 = x3;
                SILU4_BF16_128(s0, s1, s2, s3, py0, py1, py2, py3);
                py_vlm[0] = py0; py_vlm[1] = py1; py_vlm[2] = py2; py_vlm[3] = py3;
                PACK_SQ4_TO_S4(py0, py1, py2, py3, prev_s4);
            }

            // Main loop: steps 1..15 (ZERO VRF spills because py_vlm[0..3] lives in VLM!)
            #pragma clang loop unroll(disable)
            for (int step = 1; step < 16; ++step) {
                const int q = step & 1;
                if (q == 0) {
                    if ((step & 3) == 0) {
                        sc_vlm[9] = BCAST_DG0(sc_vlm[4]); sc_vlm[4] = ROT_DG1(sc_vlm[4]);
                    } else {
                        sc_vlm[9] = v_f32_mov_group_b(sc_vlm[9], DM_ALL_MASK, DM_SWAP_GRP, sc_vlm[9]);
                    }
                }
                const int t0 = tok_base + (step << 2);
                bfloat128 x0 = v_bf16_ld_tnsr_b((int5){ch, t0 + 0, 0, 0, 0}, qkvz);
                bfloat128 x1 = v_bf16_ld_tnsr_b((int5){ch, t0 + 1, 0, 0, 0}, qkvz);
                bfloat128 x2 = v_bf16_ld_tnsr_b((int5){ch, t0 + 2, 0, 0, 0}, qkvz);
                bfloat128 x3 = v_bf16_ld_tnsr_b((int5){ch, t0 + 3, 0, 0, 0}, qkvz);
                bfloat128 sx0, sx1, sx2, sx3;
                BCAST4_PACKED_BF16(sc_vlm[9], q, sx0, sx1, sx2, sx3);
                x0 = v_bf16_mul_b(x0, sx0); x1 = v_bf16_mul_b(x1, sx1);
                x2 = v_bf16_mul_b(x2, sx2); x3 = v_bf16_mul_b(x3, sx3);
                bfloat128 s0, s1, s2, s3, cy0, cy1, cy2, cy3, inv0, inv1, inv2, inv3;
                CONV4_VLM(c0, c1, c2, x0, x1, x2, x3, s0, s1, s2, s3);
                c0 = x1; c1 = x2; c2 = x3;
                SILU4_INTERLEAVED_L2TAIL(s0, s1, s2, s3, cy0, cy1, cy2, cy3,
                                         prev_s4, shf_c4, shf_c2, shf_c1, l2_scale, inv0, inv1, inv2, inv3);

                const int sp = step - 1;
                emit_qk_step(is_k, sp & 1, l_half + (sp << 2), item16, m0, m1,
                             inv0, inv1, inv2, inv3, q_c_or_sc, k_c, k_beta_g, q_dec, k_tail);

                if (q == 0) {
                    if ((step & 3) == 0) {
                        sc_vlm[5] = BCAST_DG0(sc_vlm[0]); sc_vlm[0] = ROT_DG1(sc_vlm[0]);
                        sc_vlm[6] = BCAST_DG0(sc_vlm[1]); sc_vlm[1] = ROT_DG1(sc_vlm[1]);
                        if (is_k) {
                            sc_vlm[7] = BCAST_DG0(sc_vlm[2]); sc_vlm[2] = ROT_DG1(sc_vlm[2]);
                            sc_vlm[8] = BCAST_DG0(sc_vlm[3]); sc_vlm[3] = ROT_DG1(sc_vlm[3]);
                        }
                    } else {
                        sc_vlm[5] = v_f32_mov_group_b(sc_vlm[5], DM_ALL_MASK, DM_SWAP_GRP, sc_vlm[5]);
                        sc_vlm[6] = v_f32_mov_group_b(sc_vlm[6], DM_ALL_MASK, DM_SWAP_GRP, sc_vlm[6]);
                        if (is_k) {
                            sc_vlm[7] = v_f32_mov_group_b(sc_vlm[7], DM_ALL_MASK, DM_SWAP_GRP, sc_vlm[7]);
                            sc_vlm[8] = v_f32_mov_group_b(sc_vlm[8], DM_ALL_MASK, DM_SWAP_GRP, sc_vlm[8]);
                        }
                    }
                }
                py_vlm[0] = cy0; py_vlm[1] = cy1; py_vlm[2] = cy2; py_vlm[3] = cy3;
                PACK_SQ4_TO_S4(cy0, cy1, cy2, cy3, prev_s4);
            }

            // Epilogue: step 15
            {
                bfloat128 inv0, inv1, inv2, inv3;
                FINISH_L2TAIL_ONLY(prev_s4, shf_c4, shf_c2, shf_c1, l2_scale, inv0, inv1, inv2, inv3);
                emit_qk_step(is_k, 1, l_half + 60, item16, m0, m1,
                             inv0, inv1, inv2, inv3, q_c_or_sc, k_c, k_beta_g, q_dec, k_tail);
            }
        }

        if (write_state && (half_id == (is_c128 ? (nc << 1) - 1 : nc - 1))) {
            if (apply_scale) {
                const float64 ws_lo = v_f32_ld_tnsr_b((int5){ch,      0, 0, 0, 0}, w_s_int);
                const float64 ws_hi = v_f32_ld_tnsr_b((int5){ch + 64, 0, 0, 0, 0}, w_s_int);
                const bfloat128 ws_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){ws_lo, ws_hi});
                c0 = v_bf16_mul_b(c0, ws_bf); c1 = v_bf16_mul_b(c1, ws_bf); c2 = v_bf16_mul_b(c2, ws_bf);
            }
            v_bf16_st_tnsr((int5){ch, 0, 0, 0, 0}, conv_state_out, c0);
            v_bf16_st_tnsr((int5){ch, 1, 0, 0, 0}, conv_state_out, c1);
            v_bf16_st_tnsr((int5){ch, 2, 0, 0, 0}, conv_state_out, c2);
        }
    }
}
