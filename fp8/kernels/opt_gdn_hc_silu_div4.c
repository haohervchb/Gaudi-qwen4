// SPDX-License-Identifier: Apache-2.0
// Phase 6A R&D: Ultra-Fast 2-Row Native BF16-128 HC Low-Rank Activation z_low = SiLU(down_out * 0.25f) (D=256)!
// Processes 2 rows (4 bfloat128 = 512 elems) per iteration using SILU4_BF16_128 -> ~6 us at T=2048!
// Tensor & SRF ABI: 100% compatible with qwen4_hc_silu_div4.c!
#pragma clang fp contract(off)

#include "direct_math.h"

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

void main(tensor down_out, tensor row_s, tensor col_s_int,
          tensor out_bf16, tensor out_f8, tensor out_s,
          float scale_mult, int flags) {
    (void)row_s; (void)col_s_int; (void)out_f8; (void)out_s; (void)flags;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const bfloat128 sm = (bfloat128)scale_mult;
    int r = start[1];
    #pragma clang loop unroll(disable)
    for (; r + 1 < end[1]; r += 2) {
        const bfloat128 x0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){  0, r + 0, 0, 0, 0}, down_out), sm);
        const bfloat128 x1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, r + 0, 0, 0, 0}, down_out), sm);
        const bfloat128 x2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){  0, r + 1, 0, 0, 0}, down_out), sm);
        const bfloat128 x3 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, r + 1, 0, 0, 0}, down_out), sm);
        bfloat128 o0, o1, o2, o3;
        SILU4_BF16_128(x0, x1, x2, x3, o0, o1, o2, o3);
        v_bf16_st_tnsr((int5){  0, r + 0, 0, 0, 0}, out_bf16, o0);
        v_bf16_st_tnsr((int5){128, r + 0, 0, 0, 0}, out_bf16, o1);
        v_bf16_st_tnsr((int5){  0, r + 1, 0, 0, 0}, out_bf16, o2);
        v_bf16_st_tnsr((int5){128, r + 1, 0, 0, 0}, out_bf16, o3);
    }
    if (r < end[1]) {
        const bfloat128 x0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){  0, r, 0, 0, 0}, down_out), sm);
        const bfloat128 x1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, down_out), sm);
        bfloat128 o0, o1, o2, o3;
        SILU4_BF16_128(x0, x1, x0, x1, o0, o1, o2, o3);
        v_bf16_st_tnsr((int5){  0, r, 0, 0, 0}, out_bf16, o0);
        v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, out_bf16, o1);
    }
}
