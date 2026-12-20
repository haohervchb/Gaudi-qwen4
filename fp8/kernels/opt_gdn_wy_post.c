// SPDX-License-Identifier: Apache-2.0
// Phase 6A R&D (v2): Zero-Branch Software-Pipelined GDN WY Post (Modes 0..4)!
//   - Dedicated zero-branch Mode 2 fast path for BF16 SRAM output (apply_scale=1, do_fp8=0, is_c128=1)!
//   - Issues next 4 HBM Z loads AT THE VERY TOP of the hv loop (100% hidden behind RMSNORM4 + SIGMOID4)!
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 o_vlm[32];     // 8 KiB VLM for per-row FP8 quant in Mode 2
__local__ bfloat128 z_ws_vlm[32];  // 8 KiB VLM: preloaded BF16 w_s_int[8192..12287]

static inline minifloat256 q4_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

#define EXP2_F32_DEG4(t, out) do {                                                               \
    const float64 _tt = (t);                                                                     \
    const int64 _nn = v_convert_f32_to_i32_b(_tt, SW_RHNE);                                      \
    const float64 _ff = _tt - v_convert_i32_to_f32_b(_nn, 0);                                    \
    const float64 _pp = (((0.0096181291f * _ff + 0.0555041087f) * _ff + 0.2402265070f) * _ff + 0.6931471806f) * _ff + 1.0f; \
    const int64 _bb = (_nn + 127) << 23;                                                         \
    (out) = _pp * (*((const float64*)&_bb));                                                     \
} while (0)

static inline float64 pack_bf16_pairs(float64 d) {
    const bfloat128 b = convert_float128_to_bfloat128((float128){d, d}, SW_RHNE);
    return *((const float64*)&b);
}

#define RMSNORM4_PACKED_BF16(O0, O1, O2, O3, C4, C2, C1, INV_D, EPS, R0, R1, R2, R3) do {        \
    const float128 _zf = {0.0f, 0.0f};                                                           \
    const float128 _q0 = v_bf16_mac_acc32_b((O0), (O0), _zf);                                    \
    const float128 _q1 = v_bf16_mac_acc32_b((O1), (O1), _zf);                                    \
    const float128 _q2 = v_bf16_mac_acc32_b((O2), (O2), _zf);                                    \
    const float128 _q3 = v_bf16_mac_acc32_b((O3), (O3), _zf);                                    \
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
    _s4 += v_f32_mov_group_b(_s4, DM_ALL_MASK, DM_SWAP_GRP, _t0);                                \
    _t0 = v_f32_shuffle_b(_s4, (C4), 0, _t0); _s4 += _t0;                                        \
    _t0 = v_f32_shuffle_b(_s4, (C2), 0, _t0); _s4 += _t0;                                        \
    _t0 = v_f32_shuffle_b(_s4, (C1), 0, _t0); _s4 += _t0;                                        \
    const float64 _v4 = _s4 * (INV_D) + (EPS);                                                   \
    float64 _e4 = as_float64((int64)0x5f375a86 - (as_int64(_v4) >> 1));                          \
    _e4 = _e4 * (1.5f - (_v4 * 0.5f) * (_e4 * _e4));                                             \
    const float64 _pk = pack_bf16_pairs(_e4);                                                    \
    (R0) = as_bfloat128(v_f32_mov_dual_group_all_b(_pk, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, _pk));\
    (R1) = as_bfloat128(v_f32_mov_dual_group_all_b(_pk, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, _pk));\
    (R2) = as_bfloat128(v_f32_mov_dual_group_all_b(_pk, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, _pk));\
    (R3) = as_bfloat128(v_f32_mov_dual_group_all_b(_pk, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, _pk));\
} while (0)

#define SIGMOID4_BF16_128(x0, x1, x2, x3, o0, o1, o2, o3) do {                                   \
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
    (o0) = v_bf16_mul_b(_r0, v_bf16_sub_b(_c2, v_bf16_mul_b(_d0, _r0)));                         \
    (o1) = v_bf16_mul_b(_r1, v_bf16_sub_b(_c2, v_bf16_mul_b(_d1, _r1)));                         \
    (o2) = v_bf16_mul_b(_r2, v_bf16_sub_b(_c2, v_bf16_mul_b(_d2, _r2)));                         \
    (o3) = v_bf16_mul_b(_r3, v_bf16_sub_b(_c2, v_bf16_mul_b(_d3, _r3)));                         \
} while (0)

static inline void pack_l32_one(tensor D_ev, tensor D_od, tensor B16, tensor dst, int idx, int m) {
    const int64 zi = 0;
    #pragma clang loop unroll(disable)
    for (int h = 0; h < 2; ++h) {
        const int64 v  = as_int64(v_f32_ld_tnsr_b((int5){0, h, idx, 0, 0}, D_ev));
        const int64 sw = v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
        int64 a = v_i32_mov_dual_group_all_b(v,  DM_ALL_MASK, 0, 0, 1, 0, MkWrA(1,0,1,0), zi);
        a       = v_i32_mov_dual_group_all_b(sw, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,1,0,1), a);
        int64 b = v_i32_mov_dual_group_all_b(v,  DM_ALL_MASK, 2, 0, 3, 0, MkWrA(1,0,1,0), zi);
        b       = v_i32_mov_dual_group_all_b(sw, DM_ALL_MASK, 0, 2, 0, 3, MkWrA(0,1,0,1), b);
        v_f32_st_tnsr((int5){0, (h << 1) + 0, m, 0, 0}, dst, as_float64(a));
        v_f32_st_tnsr((int5){0, (h << 1) + 1, m, 0, 0}, dst, as_float64(b));

        const int64 u  = as_int64(v_f32_ld_tnsr_b((int5){0, h, idx, 0, 0}, B16));
        const int64 us = v_i32_mov_group_b(u, DM_ALL_MASK, DM_SWAP_GRP, u);
        const int64 w  = as_int64(v_f32_ld_tnsr_b((int5){0, h, idx, 0, 0}, D_od));
        const int64 ws = v_i32_mov_group_b(w, DM_ALL_MASK, DM_SWAP_GRP, w);
        int64 ba = v_i32_mov_dual_group_all_b(u,  DM_ALL_MASK, 0, 0, 1, 0, MkWrA(1,0,1,0), zi);
        ba       = v_i32_mov_dual_group_all_b(us, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,1,0,1), ba);
        ba       = v_i32_mov_dual_group_all_b(ws, DM_ALL_MASK, 0, 0, 1, 0, MkWrA(2,0,2,0), ba);
        ba       = v_i32_mov_dual_group_all_b(w,  DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,2,0,2), ba);
        int64 bb = v_i32_mov_dual_group_all_b(u,  DM_ALL_MASK, 2, 0, 3, 0, MkWrA(1,0,1,0), zi);
        bb       = v_i32_mov_dual_group_all_b(us, DM_ALL_MASK, 0, 2, 0, 3, MkWrA(0,1,0,1), bb);
        bb       = v_i32_mov_dual_group_all_b(ws, DM_ALL_MASK, 2, 0, 3, 0, MkWrA(2,0,2,0), bb);
        bb       = v_i32_mov_dual_group_all_b(w,  DM_ALL_MASK, 0, 2, 0, 3, MkWrA(0,2,0,2), bb);
        v_f32_st_tnsr((int5){0, 4 + (h << 1) + 0, m, 0, 0}, dst, as_float64(ba));
        v_f32_st_tnsr((int5){0, 4 + (h << 1) + 1, m, 0, 0}, dst, as_float64(bb));
    }
}

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4,
          tensor t5, tensor t6, tensor t7, tensor t8,
          int mode, int param1, int param2, float eps) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    if (mode == 0) {
        #pragma clang loop unroll(disable)
        for (int item = start[1]; item < end[1]; ++item) {
            const int r0 = item << 3;
            const bfloat128 u0 = v_bf16_ld_tnsr_b((int5){0, r0 + 0, 0, 0, 0}, t0);
            const bfloat128 u1 = v_bf16_ld_tnsr_b((int5){0, r0 + 1, 0, 0, 0}, t0);
            const bfloat128 u2 = v_bf16_ld_tnsr_b((int5){0, r0 + 2, 0, 0, 0}, t0);
            const bfloat128 u3 = v_bf16_ld_tnsr_b((int5){0, r0 + 3, 0, 0, 0}, t0);
            const bfloat128 w0 = v_bf16_ld_tnsr_b((int5){0, r0 + 0, 0, 0, 0}, t1);
            const bfloat128 w1 = v_bf16_ld_tnsr_b((int5){0, r0 + 1, 0, 0, 0}, t1);
            const bfloat128 w2 = v_bf16_ld_tnsr_b((int5){0, r0 + 2, 0, 0, 0}, t1);
            const bfloat128 w3 = v_bf16_ld_tnsr_b((int5){0, r0 + 3, 0, 0, 0}, t1);
            v_bf16_st_tnsr((int5){0, r0 + 0, 0, 0, 0}, t2, v_bf16_sub_b(u0, w0));
            v_bf16_st_tnsr((int5){0, r0 + 1, 0, 0, 0}, t2, v_bf16_sub_b(u1, w1));
            v_bf16_st_tnsr((int5){0, r0 + 2, 0, 0, 0}, t2, v_bf16_sub_b(u2, w2));
            v_bf16_st_tnsr((int5){0, r0 + 3, 0, 0, 0}, t2, v_bf16_sub_b(u3, w3));
            const bfloat128 u4 = v_bf16_ld_tnsr_b((int5){0, r0 + 4, 0, 0, 0}, t0);
            const bfloat128 u5 = v_bf16_ld_tnsr_b((int5){0, r0 + 5, 0, 0, 0}, t0);
            const bfloat128 u6 = v_bf16_ld_tnsr_b((int5){0, r0 + 6, 0, 0, 0}, t0);
            const bfloat128 u7 = v_bf16_ld_tnsr_b((int5){0, r0 + 7, 0, 0, 0}, t0);
            const bfloat128 w4 = v_bf16_ld_tnsr_b((int5){0, r0 + 4, 0, 0, 0}, t1);
            const bfloat128 w5 = v_bf16_ld_tnsr_b((int5){0, r0 + 5, 0, 0, 0}, t1);
            const bfloat128 w6 = v_bf16_ld_tnsr_b((int5){0, r0 + 6, 0, 0, 0}, t1);
            const bfloat128 w7 = v_bf16_ld_tnsr_b((int5){0, r0 + 7, 0, 0, 0}, t1);
            v_bf16_st_tnsr((int5){0, r0 + 4, 0, 0, 0}, t2, v_bf16_sub_b(u4, w4));
            v_bf16_st_tnsr((int5){0, r0 + 5, 0, 0, 0}, t2, v_bf16_sub_b(u5, w5));
            v_bf16_st_tnsr((int5){0, r0 + 6, 0, 0, 0}, t2, v_bf16_sub_b(u6, w6));
            v_bf16_st_tnsr((int5){0, r0 + 7, 0, 0, 0}, t2, v_bf16_sub_b(u7, w7));
        }
        return;
    }

    if (mode == 1) {
        const int ci = param1;
        const int write_bf16 = param2 & 1;
        const int s_bf16_only = (param2 >> 1) & 1;
        const int write_f32_from_bf16 = (param2 >> 2) & 1;
        const int is_c128 = (param2 >> 3) & 1;

        if (s_bf16_only) {
            #pragma clang loop unroll(disable)
            for (int item = start[1]; item < end[1]; ++item) {
                const int hv = item >> 2;
                const int r_beg = (item & 3) << 5;
                const int r_end = r_beg + 32;
                const int5 g_coord = is_c128 ? (int5){63, 1, (ci << 5) + hv, 0, 0} : (int5){63, (ci << 5) + hv, 0, 0, 0};
                const float g_last = s_f32_ld_g(gen_addr(g_coord, t4));
                float64 dec_f;
                EXP2_F32_DEG4(v_f32_max_b((float64)g_last, -87.0f) * 1.4426950408889634f, dec_f);
                const bfloat128 dec_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){dec_f, dec_f});
                if (!write_f32_from_bf16) {
                    #pragma clang loop unroll(disable)
                    for (int r = r_beg; r < r_end; r += 4) {
                        const bfloat128 s0 = v_bf16_ld_tnsr_b((int5){0, r + 0, hv, 0, 0}, t0);
                        const bfloat128 s1 = v_bf16_ld_tnsr_b((int5){0, r + 1, hv, 0, 0}, t0);
                        const bfloat128 s2 = v_bf16_ld_tnsr_b((int5){0, r + 2, hv, 0, 0}, t0);
                        const bfloat128 s3 = v_bf16_ld_tnsr_b((int5){0, r + 3, hv, 0, 0}, t0);
                        const bfloat128 k0 = v_bf16_ld_tnsr_b((int5){0, r + 0, hv, 0, 0}, t1);
                        const bfloat128 k1 = v_bf16_ld_tnsr_b((int5){0, r + 1, hv, 0, 0}, t1);
                        const bfloat128 k2 = v_bf16_ld_tnsr_b((int5){0, r + 2, hv, 0, 0}, t1);
                        const bfloat128 k3 = v_bf16_ld_tnsr_b((int5){0, r + 3, hv, 0, 0}, t1);
                        v_bf16_st_tnsr((int5){0, r + 0, hv, 0, 0}, t3, v_bf16_mac_b(dec_bf, s0, k0));
                        v_bf16_st_tnsr((int5){0, r + 1, hv, 0, 0}, t3, v_bf16_mac_b(dec_bf, s1, k1));
                        v_bf16_st_tnsr((int5){0, r + 2, hv, 0, 0}, t3, v_bf16_mac_b(dec_bf, s2, k2));
                        v_bf16_st_tnsr((int5){0, r + 3, hv, 0, 0}, t3, v_bf16_mac_b(dec_bf, s3, k3));
                    }
                } else {
                    #pragma clang loop unroll(disable)
                    for (int r = r_beg; r < r_end; r += 4) {
                        const bfloat128 b0 = v_bf16_mac_b(dec_bf, v_bf16_ld_tnsr_b((int5){0, r+0, hv, 0, 0}, t0), v_bf16_ld_tnsr_b((int5){0, r+0, hv, 0, 0}, t1));
                        const bfloat128 b1 = v_bf16_mac_b(dec_bf, v_bf16_ld_tnsr_b((int5){0, r+1, hv, 0, 0}, t0), v_bf16_ld_tnsr_b((int5){0, r+1, hv, 0, 0}, t1));
                        const bfloat128 b2 = v_bf16_mac_b(dec_bf, v_bf16_ld_tnsr_b((int5){0, r+2, hv, 0, 0}, t0), v_bf16_ld_tnsr_b((int5){0, r+2, hv, 0, 0}, t1));
                        const bfloat128 b3 = v_bf16_mac_b(dec_bf, v_bf16_ld_tnsr_b((int5){0, r+3, hv, 0, 0}, t0), v_bf16_ld_tnsr_b((int5){0, r+3, hv, 0, 0}, t1));
                        v_bf16_st_tnsr((int5){0, r+0, hv, 0, 0}, t3, b0);
                        v_bf16_st_tnsr((int5){0, r+1, hv, 0, 0}, t3, b1);
                        v_bf16_st_tnsr((int5){0, r+2, hv, 0, 0}, t3, b2);
                        v_bf16_st_tnsr((int5){0, r+3, hv, 0, 0}, t3, b3);
                        const float128 f0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
                        const float128 f1 = convert_bfloat128_to_float128(b1, SW_LINEAR);
                        const float128 f2 = convert_bfloat128_to_float128(b2, SW_LINEAR);
                        const float128 f3 = convert_bfloat128_to_float128(b3, SW_LINEAR);
                        v_f32_st_tnsr((int5){0, r+0, hv, 0, 0}, t2, f0.v1); v_f32_st_tnsr((int5){64, r+0, hv, 0, 0}, t2, f0.v2);
                        v_f32_st_tnsr((int5){0, r+1, hv, 0, 0}, t2, f1.v1); v_f32_st_tnsr((int5){64, r+1, hv, 0, 0}, t2, f1.v2);
                        v_f32_st_tnsr((int5){0, r+2, hv, 0, 0}, t2, f2.v1); v_f32_st_tnsr((int5){64, r+2, hv, 0, 0}, t2, f2.v2);
                        v_f32_st_tnsr((int5){0, r+3, hv, 0, 0}, t2, f3.v1); v_f32_st_tnsr((int5){64, r+3, hv, 0, 0}, t2, f3.v2);
                    }
                }
            }
            return;
        }

        #pragma clang loop unroll(disable)
        for (int item = start[1]; item < end[1]; ++item) {
            const int hv = item >> 2;
            const int r_beg = (item & 3) << 5;
            const int r_end = r_beg + 32;
            float64 decay = 1.0f;
            if (ci >= 0) {
                const int5 g_coord = is_c128 ? (int5){63, 1, (ci << 5) + hv, 0, 0} : (int5){63, (ci << 5) + hv, 0, 0, 0};
                const float g_last = s_f32_ld_g(gen_addr(g_coord, t4));
                EXP2_F32_DEG4(v_f32_max_b((float64)g_last, -87.0f) * 1.4426950408889634f, decay);
            }
            #pragma clang loop unroll(disable)
            for (int r = r_beg; r < r_end; r += 4) {
                float64 s0l = v_f32_ld_tnsr_b((int5){0,  r + 0, hv, 0, 0}, t0);
                float64 s0h = v_f32_ld_tnsr_b((int5){64, r + 0, hv, 0, 0}, t0);
                float64 s1l = v_f32_ld_tnsr_b((int5){0,  r + 1, hv, 0, 0}, t0);
                float64 s1h = v_f32_ld_tnsr_b((int5){64, r + 1, hv, 0, 0}, t0);
                float64 s2l = v_f32_ld_tnsr_b((int5){0,  r + 2, hv, 0, 0}, t0);
                float64 s2h = v_f32_ld_tnsr_b((int5){64, r + 2, hv, 0, 0}, t0);
                float64 s3l = v_f32_ld_tnsr_b((int5){0,  r + 3, hv, 0, 0}, t0);
                float64 s3h = v_f32_ld_tnsr_b((int5){64, r + 3, hv, 0, 0}, t0);
                if (ci >= 0) {
                    s0l = v_f32_mac_b(decay, s0l, v_f32_ld_tnsr_b((int5){0,  r + 0, hv, 0, 0}, t1));
                    s0h = v_f32_mac_b(decay, s0h, v_f32_ld_tnsr_b((int5){64, r + 0, hv, 0, 0}, t1));
                    s1l = v_f32_mac_b(decay, s1l, v_f32_ld_tnsr_b((int5){0,  r + 1, hv, 0, 0}, t1));
                    s1h = v_f32_mac_b(decay, s1h, v_f32_ld_tnsr_b((int5){64, r + 1, hv, 0, 0}, t1));
                    s2l = v_f32_mac_b(decay, s2l, v_f32_ld_tnsr_b((int5){0,  r + 2, hv, 0, 0}, t1));
                    s2h = v_f32_mac_b(decay, s2h, v_f32_ld_tnsr_b((int5){64, r + 2, hv, 0, 0}, t1));
                    s3l = v_f32_mac_b(decay, s3l, v_f32_ld_tnsr_b((int5){0,  r + 3, hv, 0, 0}, t1));
                    s3h = v_f32_mac_b(decay, s3h, v_f32_ld_tnsr_b((int5){64, r + 3, hv, 0, 0}, t1));
                }
                v_f32_st_tnsr((int5){0,  r + 0, hv, 0, 0}, t2, s0l); v_f32_st_tnsr((int5){64, r + 0, hv, 0, 0}, t2, s0h);
                v_f32_st_tnsr((int5){0,  r + 1, hv, 0, 0}, t2, s1l); v_f32_st_tnsr((int5){64, r + 1, hv, 0, 0}, t2, s1h);
                v_f32_st_tnsr((int5){0,  r + 2, hv, 0, 0}, t2, s2l); v_f32_st_tnsr((int5){64, r + 2, hv, 0, 0}, t2, s2h);
                v_f32_st_tnsr((int5){0,  r + 3, hv, 0, 0}, t2, s3l); v_f32_st_tnsr((int5){64, r + 3, hv, 0, 0}, t2, s3h);
                if (write_bf16) {
                    bfloat128 b0, b1, b2, b3;
                    DM_F32_QUAD_TO_BF16_LINEAR(s0l, s0h, s1l, s1h, s2l, s2h, s3l, s3h, b0, b1, b2, b3);
                    v_bf16_st_tnsr((int5){0, r + 0, hv, 0, 0}, t3, b0);
                    v_bf16_st_tnsr((int5){0, r + 1, hv, 0, 0}, t3, b1);
                    v_bf16_st_tnsr((int5){0, r + 2, hv, 0, 0}, t3, b2);
                    v_bf16_st_tnsr((int5){0, r + 3, hv, 0, 0}, t3, b3);
                }
            }
        }
        return;
    }

    if (mode == 3) {
        const int m32 = param1;
        #pragma clang loop unroll(disable)
        for (int m = start[1]; m < end[1]; ++m) {
            pack_l32_one(t0, t1, t2, t3, m,       m);
            pack_l32_one(t0, t1, t2, t4, m32 + m, m);
        }
        return;
    }

    if (mode == 4) {
        const int64 zi = 0;
        #pragma clang loop unroll(disable)
        for (int m = start[1]; m < end[1]; ++m) {
            #pragma clang loop unroll(disable)
            for (int k = 0; k < 8; ++k) {
                const int64 l0 = as_int64(v_f32_ld_tnsr_b((int5){0, k, m, 0, 0}, t0));
                const int64 l1 = as_int64(v_f32_ld_tnsr_b((int5){0, k, m, 0, 0}, t1));
                const int64 b3 = as_int64(v_f32_ld_tnsr_b((int5){0, k, m, 0, 0}, t2));
                const int64 t01 = v_i32_mov_dual_group_all_b(l0, DM_ALL_MASK, 0, 0, 1, 0, MkWrA(3,0,3,0), zi);
                const int64 t23 = v_i32_mov_dual_group_all_b(l0, DM_ALL_MASK, 2, 0, 3, 0, MkWrA(3,0,3,0), zi);
                int64 b01 = v_i32_mov_dual_group_all_b(b3, DM_ALL_MASK, 0, 0, 1, 0, MkWrA(3,0,3,0), zi);
                b01       = v_i32_mov_dual_group_all_b(l1, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,3,0,3), b01);
                int64 b23 = v_i32_mov_dual_group_all_b(b3, DM_ALL_MASK, 2, 0, 3, 0, MkWrA(3,0,3,0), zi);
                b23       = v_i32_mov_dual_group_all_b(l1, DM_ALL_MASK, 0, 2, 0, 3, MkWrA(0,3,0,3), b23);
                const int r = k << 1;
                v_f32_st_tnsr((int5){0,      r + 0, m, 0, 0}, t3, as_float64(t01));
                v_f32_st_tnsr((int5){0,      r + 1, m, 0, 0}, t3, as_float64(t23));
                v_f32_st_tnsr((int5){0, 16 + r + 0, m, 0, 0}, t3, as_float64(b01));
                v_f32_st_tnsr((int5){0, 16 + r + 1, m, 0, 0}, t3, as_float64(b23));
            }
        }
        return;
    }

    // =========================================================================
    // MODE 2: Zero-Branch Software-Pipelined RMSNorm + VLM-Cached BF16 Z-Descale + Sigmoid!
    //   param1 bits: 0=apply_scale, 1=do_fp8, 2=use_pow2, 3=is_c128, 4=skip_bf16
    // =========================================================================
    const int apply_scale = param1 & 1;
    const int do_fp8      = (param1 >> 1) & 1;
    const int use_pow2    = (param1 >> 2) & 1;
    const int is_c128     = (param1 >> 3) & 1;
    const int write_bf16  = ((param1 >> 4) & 1) == 0;

    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8 = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 shf_c4 = *((const uchar256*)&c4_u);
    const uchar256 shf_c2 = *((const uchar256*)&c2_u);
    const uchar256 shf_c1 = *((const uchar256*)&c1_u);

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
    }

    // FAST PATH: param1 == 9 (apply_scale=1, do_fp8=0, is_c128=1, write_bf16=1 -> SRAM gn_bf!)
    // ZERO branches in inner loop + Z prefetch right at top of loop before RMSNORM4 & SIGMOID4!
    if (param1 == 9) {
        #pragma clang loop unroll(disable)
        for (int tok = start[1]; tok < end[1]; ++tok) {
            const int ci = tok >> 7;
            const int l  = tok & 127;
            const bfloat128 xs_bf = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, tok, 0, 0, 0}, t4));

            bfloat128 z0 = v_bf16_ld_tnsr_b((int5){8192 +   0, tok, 0, 0, 0}, t2);
            bfloat128 z1 = v_bf16_ld_tnsr_b((int5){8192 + 128, tok, 0, 0, 0}, t2);
            bfloat128 z2 = v_bf16_ld_tnsr_b((int5){8192 + 256, tok, 0, 0, 0}, t2);
            bfloat128 z3 = v_bf16_ld_tnsr_b((int5){8192 + 384, tok, 0, 0, 0}, t2);

            #pragma clang loop unroll(disable)
            for (int hv = 0; hv < 32; hv += 4) {
                const int m0 = (ci << 5) + hv;
                const int zcn = (hv < 28) ? (8192 + ((hv + 4) << 7)) : (8192 + (hv << 7));

                // Issue next 4 HBM Z loads FIRST so they hide 100% behind RMSNORM4 + SIGMOID4!
                const bfloat128 nz0 = v_bf16_ld_tnsr_b((int5){zcn +   0, tok, 0, 0, 0}, t2);
                const bfloat128 nz1 = v_bf16_ld_tnsr_b((int5){zcn + 128, tok, 0, 0, 0}, t2);
                const bfloat128 nz2 = v_bf16_ld_tnsr_b((int5){zcn + 256, tok, 0, 0, 0}, t2);
                const bfloat128 nz3 = v_bf16_ld_tnsr_b((int5){zcn + 384, tok, 0, 0, 0}, t2);

                const bfloat128 o0 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){0, l, m0 + 0, 0, 0}, t0),
                                                  v_bf16_ld_tnsr_b((int5){0, l, m0 + 0, 0, 0}, t1));
                const bfloat128 o1 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){0, l, m0 + 1, 0, 0}, t0),
                                                  v_bf16_ld_tnsr_b((int5){0, l, m0 + 1, 0, 0}, t1));
                const bfloat128 o2 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){0, l, m0 + 2, 0, 0}, t0),
                                                  v_bf16_ld_tnsr_b((int5){0, l, m0 + 2, 0, 0}, t1));
                const bfloat128 o3 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){0, l, m0 + 3, 0, 0}, t0),
                                                  v_bf16_ld_tnsr_b((int5){0, l, m0 + 3, 0, 0}, t1));

                bfloat128 r0, r1, r2, r3;
                RMSNORM4_PACKED_BF16(o0, o1, o2, o3, shf_c4, shf_c2, shf_c1, inv_d, eps, r0, r1, r2, r3);

                z0 = v_bf16_mul_b(z0, v_bf16_mul_b(z_ws_vlm[hv + 0], xs_bf));
                z1 = v_bf16_mul_b(z1, v_bf16_mul_b(z_ws_vlm[hv + 1], xs_bf));
                z2 = v_bf16_mul_b(z2, v_bf16_mul_b(z_ws_vlm[hv + 2], xs_bf));
                z3 = v_bf16_mul_b(z3, v_bf16_mul_b(z_ws_vlm[hv + 3], xs_bf));

                bfloat128 sg0, sg1, sg2, sg3;
                SIGMOID4_BF16_128(z0, z1, z2, z3, sg0, sg1, sg2, sg3);

                v_bf16_st_tnsr((int5){(hv + 0) << 7, tok, 0, 0, 0}, t6, v_bf16_mul_b(v_bf16_mul_b(o0, nw_bf), v_bf16_mul_b(r0, sg0)));
                v_bf16_st_tnsr((int5){(hv + 1) << 7, tok, 0, 0, 0}, t6, v_bf16_mul_b(v_bf16_mul_b(o1, nw_bf), v_bf16_mul_b(r1, sg1)));
                v_bf16_st_tnsr((int5){(hv + 2) << 7, tok, 0, 0, 0}, t6, v_bf16_mul_b(v_bf16_mul_b(o2, nw_bf), v_bf16_mul_b(r2, sg2)));
                v_bf16_st_tnsr((int5){(hv + 3) << 7, tok, 0, 0, 0}, t6, v_bf16_mul_b(v_bf16_mul_b(o3, nw_bf), v_bf16_mul_b(r3, sg3)));

                z0 = nz0; z1 = nz1; z2 = nz2; z3 = nz3;
            }
        }
        return;
    }

    // Generic Mode 2 path (do_fp8 / apply_scale=0 / c64)
    const bfloat128 c_n240 = (bfloat128)(-240.0f);
    const bfloat128 c_p240 = (bfloat128)(240.0f);

    #pragma clang loop unroll(disable)
    for (int tok = start[1]; tok < end[1]; ++tok) {
        const int ci = is_c128 ? (tok >> 7) : (tok >> 6);
        const int l  = is_c128 ? (tok & 127) : (tok & 63);
        const bfloat128 xs_bf = apply_scale
            ? (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, tok, 0, 0, 0}, t4))
            : (bfloat128)1.0f;
        bfloat128 amax_bf = (bfloat128)0.0f;

        bfloat128 z0 = v_bf16_ld_tnsr_b((int5){8192 +   0, tok, 0, 0, 0}, t2);
        bfloat128 z1 = v_bf16_ld_tnsr_b((int5){8192 + 128, tok, 0, 0, 0}, t2);
        bfloat128 z2 = v_bf16_ld_tnsr_b((int5){8192 + 256, tok, 0, 0, 0}, t2);
        bfloat128 z3 = v_bf16_ld_tnsr_b((int5){8192 + 384, tok, 0, 0, 0}, t2);

        #pragma clang loop unroll(disable)
        for (int hv = 0; hv < 32; hv += 4) {
            const int m0 = (ci << 5) + hv;
            const int zcn = (hv < 28) ? (8192 + ((hv + 4) << 7)) : (8192 + (hv << 7));
            const bfloat128 nz0 = v_bf16_ld_tnsr_b((int5){zcn +   0, tok, 0, 0, 0}, t2);
            const bfloat128 nz1 = v_bf16_ld_tnsr_b((int5){zcn + 128, tok, 0, 0, 0}, t2);
            const bfloat128 nz2 = v_bf16_ld_tnsr_b((int5){zcn + 256, tok, 0, 0, 0}, t2);
            const bfloat128 nz3 = v_bf16_ld_tnsr_b((int5){zcn + 384, tok, 0, 0, 0}, t2);

            const bfloat128 o0 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){0, l, m0 + 0, 0, 0}, t0),
                                              v_bf16_ld_tnsr_b((int5){0, l, m0 + 0, 0, 0}, t1));
            const bfloat128 o1 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){0, l, m0 + 1, 0, 0}, t0),
                                              v_bf16_ld_tnsr_b((int5){0, l, m0 + 1, 0, 0}, t1));
            const bfloat128 o2 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){0, l, m0 + 2, 0, 0}, t0),
                                              v_bf16_ld_tnsr_b((int5){0, l, m0 + 2, 0, 0}, t1));
            const bfloat128 o3 = v_bf16_add_b(v_bf16_ld_tnsr_b((int5){0, l, m0 + 3, 0, 0}, t0),
                                              v_bf16_ld_tnsr_b((int5){0, l, m0 + 3, 0, 0}, t1));

            bfloat128 r0, r1, r2, r3;
            RMSNORM4_PACKED_BF16(o0, o1, o2, o3, shf_c4, shf_c2, shf_c1, inv_d, eps, r0, r1, r2, r3);

            if (apply_scale) {
                z0 = v_bf16_mul_b(z0, v_bf16_mul_b(z_ws_vlm[hv + 0], xs_bf));
                z1 = v_bf16_mul_b(z1, v_bf16_mul_b(z_ws_vlm[hv + 1], xs_bf));
                z2 = v_bf16_mul_b(z2, v_bf16_mul_b(z_ws_vlm[hv + 2], xs_bf));
                z3 = v_bf16_mul_b(z3, v_bf16_mul_b(z_ws_vlm[hv + 3], xs_bf));
            }
            bfloat128 sg0, sg1, sg2, sg3;
            SIGMOID4_BF16_128(z0, z1, z2, z3, sg0, sg1, sg2, sg3);

            const bfloat128 g0 = v_bf16_mul_b(v_bf16_mul_b(o0, nw_bf), v_bf16_mul_b(r0, sg0));
            const bfloat128 g1 = v_bf16_mul_b(v_bf16_mul_b(o1, nw_bf), v_bf16_mul_b(r1, sg1));
            const bfloat128 g2 = v_bf16_mul_b(v_bf16_mul_b(o2, nw_bf), v_bf16_mul_b(r2, sg2));
            const bfloat128 g3 = v_bf16_mul_b(v_bf16_mul_b(o3, nw_bf), v_bf16_mul_b(r3, sg3));

            if (write_bf16) {
                v_bf16_st_tnsr((int5){(hv + 0) << 7, tok, 0, 0, 0}, t6, g0);
                v_bf16_st_tnsr((int5){(hv + 1) << 7, tok, 0, 0, 0}, t6, g1);
                v_bf16_st_tnsr((int5){(hv + 2) << 7, tok, 0, 0, 0}, t6, g2);
                v_bf16_st_tnsr((int5){(hv + 3) << 7, tok, 0, 0, 0}, t6, g3);
            }
            if (do_fp8) {
                o_vlm[hv + 0] = g0; o_vlm[hv + 1] = g1;
                o_vlm[hv + 2] = g2; o_vlm[hv + 3] = g3;
                const bfloat128 m01 = v_bf16_max_b(v_bf16_abs_b(g0), v_bf16_abs_b(g1));
                const bfloat128 m23 = v_bf16_max_b(v_bf16_abs_b(g2), v_bf16_abs_b(g3));
                amax_bf = v_bf16_max_b(amax_bf, v_bf16_max_b(m01, m23));
            }
            z0 = nz0; z1 = nz1; z2 = nz2; z3 = nz3;
        }
        if (do_fp8) {
            const float64_pair_t ap = v_convert_bf16_to_f32_all_b(amax_bf);
            const float64 row_amax = dm_bf16_round64(dm_row_max(v_f32_max_b(ap.v1, ap.v2)));
            const float64_pair_t sc = use_pow2 ? dm_pow2_scale(row_amax) : dm_linear_scale_2nr(row_amax, 1.0e-12f);
            v_f32_st_tnsr_partial((int5){0, tok, 0, 0, 0}, t8, sc.v1, 0, 0);
            const bfloat128 inv_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){sc.v2, sc.v2});
            #pragma clang loop unroll(disable)
            for (int k = 0; k < 8; ++k) {
                const int b = k << 2;
                const bfloat128 s0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(o_vlm[b + 0], inv_bf), c_n240), c_p240);
                const bfloat128 s1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(o_vlm[b + 1], inv_bf), c_n240), c_p240);
                const bfloat128 s2 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(o_vlm[b + 2], inv_bf), c_n240), c_p240);
                const bfloat128 s3 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(o_vlm[b + 3], inv_bf), c_n240), c_p240);
                minifloat256 q0, q1;
                DM_BF16_QUAD_TO_F8_256(s0, s1, s2, s3, q0, q1);
                v_f8_st_tnsr((int5){(k << 9) +   0, tok, 0, 0, 0}, t7, q4_clear_neg0_f8(q0));
                v_f8_st_tnsr((int5){(k << 9) + 256, tok, 0, 0, 0}, t7, q4_clear_neg0_f8(q1));
            }
        }
    }
}
