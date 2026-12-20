// SPDX-License-Identifier: Apache-2.0
// Phase 6A R&D (v2): 2-Row Interleaved Prefill Router Top-8 + 2-Row Interleaved Fused Shared-Expert SwiGLU
// + Fused Scaleless FP8 De-Scale of `sh_w13_f8`!
// Interleaves BOTH shared-gate dot products, reductions, 2-way FP32 sigmoids, AND HBM sh_gu prefetches!
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 q4p_sh_gw_bf[16];   // 4 KiB VLM: preloaded BF16 sh_gate_w [2048]
__local__ bfloat128 q4p_sh_ws_bf[8];    // 2 KiB VLM: preloaded BF16 sh_w13_s_int [1024]

#define ROW_MAX2_M(a, b, c4, c2, c1) do {                                                        \
    (a) = v_f32_max_b((a), v_f32_mov_dual_group_all_b((a), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (a))); \
    (b) = v_f32_max_b((b), v_f32_mov_dual_group_all_b((b), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (b))); \
    (a) = v_f32_max_b((a), v_f32_mov_dual_group_all_b((a), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (a))); \
    (b) = v_f32_max_b((b), v_f32_mov_dual_group_all_b((b), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (b))); \
    (a) = v_f32_max_b((a), v_f32_mov_group_b((a), DM_ALL_MASK, DM_SWAP_GRP, (a)));               \
    (b) = v_f32_max_b((b), v_f32_mov_group_b((b), DM_ALL_MASK, DM_SWAP_GRP, (b)));               \
    (a) = v_f32_max_b((a), v_f32_shuffle_b((a), (c4), 0, (a)));                                  \
    (b) = v_f32_max_b((b), v_f32_shuffle_b((b), (c4), 0, (b)));                                  \
    (a) = v_f32_max_b((a), v_f32_shuffle_b((a), (c2), 0, (a)));                                  \
    (b) = v_f32_max_b((b), v_f32_shuffle_b((b), (c2), 0, (b)));                                  \
    (a) = v_f32_max_b((a), v_f32_shuffle_b((a), (c1), 0, (a)));                                  \
    (b) = v_f32_max_b((b), v_f32_shuffle_b((b), (c1), 0, (b)));                                  \
} while (0)

#define ROW_MIN2_I32_M(a, b, c4, c2, c1) do {                                                    \
    (a) = v_i32_min_b((a), v_i32_mov_dual_group_all_b((a), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (a))); \
    (b) = v_i32_min_b((b), v_i32_mov_dual_group_all_b((b), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (b))); \
    (a) = v_i32_min_b((a), v_i32_mov_dual_group_all_b((a), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (a))); \
    (b) = v_i32_min_b((b), v_i32_mov_dual_group_all_b((b), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (b))); \
    (a) = v_i32_min_b((a), v_i32_mov_group_b((a), DM_ALL_MASK, DM_SWAP_GRP, (a)));               \
    (b) = v_i32_min_b((b), v_i32_mov_group_b((b), DM_ALL_MASK, DM_SWAP_GRP, (b)));               \
    (a) = v_i32_min_b((a), v_i32_shuffle_b((a), (c4), 0, (a)));                                  \
    (b) = v_i32_min_b((b), v_i32_shuffle_b((b), (c4), 0, (b)));                                  \
    (a) = v_i32_min_b((a), v_i32_shuffle_b((a), (c2), 0, (a)));                                  \
    (b) = v_i32_min_b((b), v_i32_shuffle_b((b), (c2), 0, (b)));                                  \
    (a) = v_i32_min_b((a), v_i32_shuffle_b((a), (c1), 0, (a)));                                  \
    (b) = v_i32_min_b((b), v_i32_shuffle_b((b), (c1), 0, (b)));                                  \
} while (0)

#define ROW_SUM2_M(a, b, c4, c2, c1) do {                                                        \
    (a) += v_f32_mov_dual_group_all_b((a), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (a));             \
    (b) += v_f32_mov_dual_group_all_b((b), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (b));             \
    (a) += v_f32_mov_dual_group_all_b((a), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (a));             \
    (b) += v_f32_mov_dual_group_all_b((b), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (b));             \
    (a) += v_f32_mov_group_b((a), DM_ALL_MASK, DM_SWAP_GRP, (a));                                \
    (b) += v_f32_mov_group_b((b), DM_ALL_MASK, DM_SWAP_GRP, (b));                                \
    (a) += v_f32_shuffle_b((a), (c4), 0, (a));                                                   \
    (b) += v_f32_shuffle_b((b), (c4), 0, (b));                                                   \
    (a) += v_f32_shuffle_b((a), (c2), 0, (a));                                                   \
    (b) += v_f32_shuffle_b((b), (c2), 0, (b));                                                   \
    (a) += v_f32_shuffle_b((a), (c1), 0, (a));                                                   \
    (b) += v_f32_shuffle_b((b), (c1), 0, (b));                                                   \
} while (0)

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

static inline void emit_shared_2rows(tensor x, tensor sh_gu, tensor x_s, tensor sh_act,
                                     int r0, int r1, int has2, int do_sh_ds,
                                     uchar256 c4, uchar256 c2, uchar256 c1) {
    const float128 zf = {0.0f, 0.0f};
    float128 a0 = zf, a1 = zf, b0 = zf, b1 = zf;
    // 2-row interleaved dot product (hides HBM x load latency & MAC latency!)
    bfloat128 xa0 = v_bf16_ld_tnsr_b((int5){  0, r0, 0, 0, 0}, x);
    bfloat128 xa1 = v_bf16_ld_tnsr_b((int5){128, r0, 0, 0, 0}, x);
    bfloat128 xb0 = v_bf16_ld_tnsr_b((int5){  0, r1, 0, 0, 0}, x);
    bfloat128 xb1 = v_bf16_ld_tnsr_b((int5){128, r1, 0, 0, 0}, x);
    #pragma clang loop unroll(disable)
    for (int t = 0; t < 16; t += 2) {
        const int cn = (t < 14) ? ((t + 2) << 7) : (t << 7);
        const bfloat128 nxa0 = v_bf16_ld_tnsr_b((int5){cn +   0, r0, 0, 0, 0}, x);
        const bfloat128 nxa1 = v_bf16_ld_tnsr_b((int5){cn + 128, r0, 0, 0, 0}, x);
        const bfloat128 nxb0 = v_bf16_ld_tnsr_b((int5){cn +   0, r1, 0, 0, 0}, x);
        const bfloat128 nxb1 = v_bf16_ld_tnsr_b((int5){cn + 128, r1, 0, 0, 0}, x);
        const bfloat128 w0 = q4p_sh_gw_bf[t + 0];
        const bfloat128 w1 = q4p_sh_gw_bf[t + 1];
        a0 = v_bf16_mac_acc32_b(xa0, w0, a0, (e_no_negation) << 1);
        b0 = v_bf16_mac_acc32_b(xb0, w0, b0, (e_no_negation) << 1);
        a1 = v_bf16_mac_acc32_b(xa1, w1, a1, (e_no_negation) << 1);
        b1 = v_bf16_mac_acc32_b(xb1, w1, b1, (e_no_negation) << 1);
        xa0 = nxa0; xa1 = nxa1; xb0 = nxb0; xb1 = nxb1;
    }
    // Prefetch row r0's sh_gu BEFORE the 2-way reduction + 2-way sigmoid!
    bfloat128 g0 = v_bf16_ld_tnsr_b((int5){  0, r0, 0, 0, 0}, sh_gu);
    bfloat128 g1 = v_bf16_ld_tnsr_b((int5){128, r0, 0, 0, 0}, sh_gu);
    bfloat128 g2 = v_bf16_ld_tnsr_b((int5){256, r0, 0, 0, 0}, sh_gu);
    bfloat128 g3 = v_bf16_ld_tnsr_b((int5){384, r0, 0, 0, 0}, sh_gu);
    bfloat128 u0 = v_bf16_ld_tnsr_b((int5){512, r0, 0, 0, 0}, sh_gu);
    bfloat128 u1 = v_bf16_ld_tnsr_b((int5){640, r0, 0, 0, 0}, sh_gu);
    bfloat128 u2 = v_bf16_ld_tnsr_b((int5){768, r0, 0, 0, 0}, sh_gu);
    bfloat128 u3 = v_bf16_ld_tnsr_b((int5){896, r0, 0, 0, 0}, sh_gu);

    float64 da = (a0.v1 + a1.v1) + (a0.v2 + a1.v2);
    float64 db = (b0.v1 + b1.v1) + (b0.v2 + b1.v2);
    ROW_SUM2_M(da, db, c4, c2, c1);
    float64 ea, eb;
    EXP2_F32_2WAY_DEG4(v_f32_min_b(v_f32_max_b(da, -87.0f), 87.0f) * (-1.4426950408889634f),
                       v_f32_min_b(v_f32_max_b(db, -87.0f), 87.0f) * (-1.4426950408889634f), ea, eb);
    const float64 dsa = 1.0f + ea, dsb = 1.0f + eb;
    float64 rga = as_float64((int64)0x7ef311c3 - as_int64(dsa));
    float64 rgb = as_float64((int64)0x7ef311c3 - as_int64(dsb));
    rga = rga * (2.0f - dsa * rga); rgb = rgb * (2.0f - dsb * rgb);
    rga = rga * (2.0f - dsa * rga); rgb = rgb * (2.0f - dsb * rgb);
    const bfloat128 gsc0 = v_convert_f32_to_bf16_all_b((float64_pair_t){rga, rga});
    const bfloat128 gsc1 = v_convert_f32_to_bf16_all_b((float64_pair_t){rgb, rgb});

    const bfloat128 xs0 = do_sh_ds ? (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0, 0, 0, 0}, x_s)) : (bfloat128)1.0f;
    const bfloat128 xs1 = do_sh_ds ? (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, 0, 0, 0}, x_s)) : (bfloat128)1.0f;

    // Emit row r0 while row r1's sh_gu is prefetched right before SILU4(r0)!
    if (do_sh_ds) {
        g0 = v_bf16_mul_b(g0, v_bf16_mul_b(q4p_sh_ws_bf[0], xs0));
        g1 = v_bf16_mul_b(g1, v_bf16_mul_b(q4p_sh_ws_bf[1], xs0));
        g2 = v_bf16_mul_b(g2, v_bf16_mul_b(q4p_sh_ws_bf[2], xs0));
        g3 = v_bf16_mul_b(g3, v_bf16_mul_b(q4p_sh_ws_bf[3], xs0));
        u0 = v_bf16_mul_b(u0, v_bf16_mul_b(q4p_sh_ws_bf[4], xs0));
        u1 = v_bf16_mul_b(u1, v_bf16_mul_b(q4p_sh_ws_bf[5], xs0));
        u2 = v_bf16_mul_b(u2, v_bf16_mul_b(q4p_sh_ws_bf[6], xs0));
        u3 = v_bf16_mul_b(u3, v_bf16_mul_b(q4p_sh_ws_bf[7], xs0));
    }
    bfloat128 h0 = v_bf16_ld_tnsr_b((int5){  0, r1, 0, 0, 0}, sh_gu);
    bfloat128 h1 = v_bf16_ld_tnsr_b((int5){128, r1, 0, 0, 0}, sh_gu);
    bfloat128 h2 = v_bf16_ld_tnsr_b((int5){256, r1, 0, 0, 0}, sh_gu);
    bfloat128 h3 = v_bf16_ld_tnsr_b((int5){384, r1, 0, 0, 0}, sh_gu);
    bfloat128 s0, s1, s2, s3;
    SILU4_BF16_128(g0, g1, g2, g3, s0, s1, s2, s3);
    v_bf16_st_tnsr((int5){  0, r0, 0, 0, 0}, sh_act, v_bf16_mul_b(v_bf16_mul_b(s0, u0), gsc0));
    v_bf16_st_tnsr((int5){128, r0, 0, 0, 0}, sh_act, v_bf16_mul_b(v_bf16_mul_b(s1, u1), gsc0));
    v_bf16_st_tnsr((int5){256, r0, 0, 0, 0}, sh_act, v_bf16_mul_b(v_bf16_mul_b(s2, u2), gsc0));
    v_bf16_st_tnsr((int5){384, r0, 0, 0, 0}, sh_act, v_bf16_mul_b(v_bf16_mul_b(s3, u3), gsc0));

    if (has2) {
        bfloat128 v0 = v_bf16_ld_tnsr_b((int5){512, r1, 0, 0, 0}, sh_gu);
        bfloat128 v1 = v_bf16_ld_tnsr_b((int5){640, r1, 0, 0, 0}, sh_gu);
        bfloat128 v2 = v_bf16_ld_tnsr_b((int5){768, r1, 0, 0, 0}, sh_gu);
        bfloat128 v3 = v_bf16_ld_tnsr_b((int5){896, r1, 0, 0, 0}, sh_gu);
        if (do_sh_ds) {
            h0 = v_bf16_mul_b(h0, v_bf16_mul_b(q4p_sh_ws_bf[0], xs1));
            h1 = v_bf16_mul_b(h1, v_bf16_mul_b(q4p_sh_ws_bf[1], xs1));
            h2 = v_bf16_mul_b(h2, v_bf16_mul_b(q4p_sh_ws_bf[2], xs1));
            h3 = v_bf16_mul_b(h3, v_bf16_mul_b(q4p_sh_ws_bf[3], xs1));
            v0 = v_bf16_mul_b(v0, v_bf16_mul_b(q4p_sh_ws_bf[4], xs1));
            v1 = v_bf16_mul_b(v1, v_bf16_mul_b(q4p_sh_ws_bf[5], xs1));
            v2 = v_bf16_mul_b(v2, v_bf16_mul_b(q4p_sh_ws_bf[6], xs1));
            v3 = v_bf16_mul_b(v3, v_bf16_mul_b(q4p_sh_ws_bf[7], xs1));
        }
        bfloat128 t0, t1, t2, t3;
        SILU4_BF16_128(h0, h1, h2, h3, t0, t1, t2, t3);
        v_bf16_st_tnsr((int5){  0, r1, 0, 0, 0}, sh_act, v_bf16_mul_b(v_bf16_mul_b(t0, v0), gsc1));
        v_bf16_st_tnsr((int5){128, r1, 0, 0, 0}, sh_act, v_bf16_mul_b(v_bf16_mul_b(t1, v1), gsc1));
        v_bf16_st_tnsr((int5){256, r1, 0, 0, 0}, sh_act, v_bf16_mul_b(v_bf16_mul_b(t2, v2), gsc1));
        v_bf16_st_tnsr((int5){384, r1, 0, 0, 0}, sh_act, v_bf16_mul_b(v_bf16_mul_b(t3, v3), gsc1));
    }
}

void main(tensor router_logits, tensor x, tensor sh_gate_w, tensor sh_gu,
          tensor x_s, tensor sh_w13_s_int,
          tensor topk_ids, tensor topk_wts, tensor sh_act,
          int flags, int n_tpcs_srf) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int do_shared = flags & 1;
    const int do_sh_ds  = (flags >> 1) & 1;
    const int do_route  = !(flags & 4);

    const int T = get_dim_size(router_logits, 1);
    const int n_blk = T >> 3;
    const int t_beg = (n_blk >= n_tpcs) ? (((n_blk * tid) / n_tpcs) << 3) : ((T * tid) / n_tpcs);
    const int t_end = (n_blk >= n_tpcs) ? (((n_blk * (tid + 1)) / n_tpcs) << 3) : ((T * (tid + 1)) / n_tpcs);
    if (t_beg >= t_end) return;

    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8 = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4_u);
    const uchar256 c2 = *((const uchar256*)&c2_u);
    const uchar256 c1 = *((const uchar256*)&c1_u);

    const int64 l0 = (int64)lid;
    const int64 l1 = l0 + 64, l2 = l0 + 128, l3 = l0 + 192;
    const float64 ninf = as_float64((int64)0xff800000);
    const bool64 in_k = v_i32_cmp_less_b(l0, 8);

    if (do_shared) {
        const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
        const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
        const int64 pick_hi = (int64)((lid >> 2) & 1u);
        #pragma clang loop unroll(disable)
        for (int t = 0; t < 16; ++t) {
            const int c = t << 7;
            const float64_pair_t p = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, sh_gate_w),
                v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, sh_gate_w), shuf_eo, pick_hi);
            q4p_sh_gw_bf[t] = v_convert_f32_to_bf16_all_b(p);
        }
        if (do_sh_ds) {
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 8; ++t) {
                const int c = t << 7;
                const float64_pair_t sp = {
                    v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, sh_w13_s_int),
                    v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, sh_w13_s_int)
                };
                q4p_sh_ws_bf[t] = v_convert_f32_to_bf16_all_b(sp);
            }
        }
    }

    #pragma clang loop unroll(disable)
    for (int r = t_beg; r < t_end; r += 2) {
        const int has2 = (r + 1 < t_end);
        const int r1 = has2 ? (r + 1) : r;

        if (do_route) {
            float64 a0 = v_f32_ld_tnsr_b((int5){  0, r,  0, 0, 0}, router_logits);
            float64 a1 = v_f32_ld_tnsr_b((int5){ 64, r,  0, 0, 0}, router_logits);
            float64 a2 = v_f32_ld_tnsr_b((int5){128, r,  0, 0, 0}, router_logits);
            float64 a3 = v_f32_ld_tnsr_b((int5){192, r,  0, 0, 0}, router_logits);
            float64 b0 = v_f32_ld_tnsr_b((int5){  0, r1, 0, 0, 0}, router_logits);
            float64 b1 = v_f32_ld_tnsr_b((int5){ 64, r1, 0, 0, 0}, router_logits);
            float64 b2 = v_f32_ld_tnsr_b((int5){128, r1, 0, 0, 0}, router_logits);
            float64 b3 = v_f32_ld_tnsr_b((int5){192, r1, 0, 0, 0}, router_logits);

            float64 tv_a = 0.0f, tv_b = 0.0f, mv_a = 0.0f, mv_b = 0.0f;
            int64 ti_a = 0, ti_b = 0;

            #pragma clang loop unroll(disable)
            for (int k = 0; k < 8; ++k) {
                const bool64 ga1 = v_f32_cmp_grt_b(a1, a0), gb1 = v_f32_cmp_grt_b(b1, b0);
                const float64 ma01 = v_f32_mov_vb(a1, 0, a0, ga1, 0), mb01 = v_f32_mov_vb(b1, 0, b0, gb1, 0);
                const int64   ea01 = v_i32_mov_vb(l1, 0, l0, ga1, 0), eb01 = v_i32_mov_vb(l1, 0, l0, gb1, 0);

                const bool64 ga3 = v_f32_cmp_grt_b(a3, a2), gb3 = v_f32_cmp_grt_b(b3, b2);
                const float64 ma23 = v_f32_mov_vb(a3, 0, a2, ga3, 0), mb23 = v_f32_mov_vb(b3, 0, b2, gb3, 0);
                const int64   ea23 = v_i32_mov_vb(l3, 0, l2, ga3, 0), eb23 = v_i32_mov_vb(l3, 0, l2, gb3, 0);

                const bool64 ga23 = v_f32_cmp_grt_b(ma23, ma01), gb23 = v_f32_cmp_grt_b(mb23, mb01);
                const float64 mxa = v_f32_mov_vb(ma23, 0, ma01, ga23, 0), mxb = v_f32_mov_vb(mb23, 0, mb01, gb23, 0);
                const int64   cea = v_i32_mov_vb(ea23, 0, ea01, ga23, 0), ceb = v_i32_mov_vb(eb23, 0, eb01, gb23, 0);

                float64 bva = mxa, bvb = mxb;
                ROW_MAX2_M(bva, bvb, c4, c2, c1);
                int64 bea = v_i32_mov_vb(cea, 0, (int64)1024, v_f32_cmp_eq_b(mxa, bva), 0);
                int64 beb = v_i32_mov_vb(ceb, 0, (int64)1024, v_f32_cmp_eq_b(mxb, bvb), 0);
                ROW_MIN2_I32_M(bea, beb, c4, c2, c1);

                if (k == 0) { mv_a = bva; mv_b = bvb; }
                const bool64 is_k = v_i32_cmp_eq_b(l0, k);
                tv_a = v_f32_mov_vb(bva, 0, tv_a, is_k, 0); tv_b = v_f32_mov_vb(bvb, 0, tv_b, is_k, 0);
                ti_a = v_i32_mov_vb(bea, 0, ti_a, is_k, 0); ti_b = v_i32_mov_vb(beb, 0, ti_b, is_k, 0);

                a0 = v_f32_mov_vb(ninf, 0, a0, v_i32_cmp_eq_b(l0, bea), 0);
                a1 = v_f32_mov_vb(ninf, 0, a1, v_i32_cmp_eq_b(l1, bea), 0);
                a2 = v_f32_mov_vb(ninf, 0, a2, v_i32_cmp_eq_b(l2, bea), 0);
                a3 = v_f32_mov_vb(ninf, 0, a3, v_i32_cmp_eq_b(l3, bea), 0);
                b0 = v_f32_mov_vb(ninf, 0, b0, v_i32_cmp_eq_b(l0, beb), 0);
                b1 = v_f32_mov_vb(ninf, 0, b1, v_i32_cmp_eq_b(l1, beb), 0);
                b2 = v_f32_mov_vb(ninf, 0, b2, v_i32_cmp_eq_b(l2, beb), 0);
                b3 = v_f32_mov_vb(ninf, 0, b3, v_i32_cmp_eq_b(l3, beb), 0);
            }

            v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, topk_ids, ti_a, 7, 0);
            if (has2) v_i32_st_tnsr_partial((int5){0, r1, 0, 0, 0}, topk_ids, ti_b, 7, 0);

            float64 ea, eb;
            EXP2_F32_2WAY_DEG4(v_f32_max_b(tv_a - mv_a, -87.0f) * 1.4426950408889634f,
                               v_f32_max_b(tv_b - mv_b, -87.0f) * 1.4426950408889634f, ea, eb);
            ea = v_f32_mov_vb(ea, 0, (float64)0.0f, in_k, 0);
            eb = v_f32_mov_vb(eb, 0, (float64)0.0f, in_k, 0);
            float64 sa = ea, sb = eb;
            ROW_SUM2_M(sa, sb, c4, c2, c1);
            float64 ra = as_float64((int64)0x7ef311c3 - as_int64(sa));
            float64 rb = as_float64((int64)0x7ef311c3 - as_int64(sb));
            ra = ra * (2.0f - sa * ra); rb = rb * (2.0f - sb * rb);
            ra = ra * (2.0f - sa * ra); rb = rb * (2.0f - sb * rb);
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, topk_wts, ea * ra, 7, 0);
            if (has2) v_f32_st_tnsr_partial((int5){0, r1, 0, 0, 0}, topk_wts, eb * rb, 7, 0);
        }

        if (do_shared) {
            emit_shared_2rows(x, sh_gu, x_s, sh_act, r, r1, has2, do_sh_ds, c4, c2, c1);
        }
    }
}
