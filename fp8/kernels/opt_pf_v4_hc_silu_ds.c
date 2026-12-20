// SPDX-License-Identifier: Apache-2.0
// Prefill-V4 Track A1: Native BF16-128 HC Low-Rank Activation z_low = SiLU(down_out * 0.25f)
// with Optional Fused FP8 De-Scale (`flags & 1`: row_s[r] * col_s_int[c] * scale_mult)!
// 100% ABI compatible with `opt_pf_hc_silu_div4.c` (SRAM -> SRAM, 0 VLM needed!).
#pragma clang fp contract(off)

#include "direct_math.h"

#define SILU4_BF16_128_NEG(x0, x1, x2, x3, o0, o1, o2, o3) do {                                  \
    const bfloat128 _cmin = (bfloat128)(-80.0f), _cmax = (bfloat128)80.0f;                       \
    const bfloat128 _cm128 = (bfloat128)(-184.664965f);                                          \
    const bfloat128 _c1   = (bfloat128)1.0f, _c2 = (bfloat128)2.0f;                              \
    const short128 _cbias = (short128)0x3f7a, _cmag = (short128)0x7ef0;                          \
    bfloat128 _z0 = v_bf16_min_b(v_bf16_max_b((x0), _cmin), _cmax);                              \
    bfloat128 _z1 = v_bf16_min_b(v_bf16_max_b((x1), _cmin), _cmax);                              \
    bfloat128 _z2 = v_bf16_min_b(v_bf16_max_b((x2), _cmin), _cmax);                              \
    bfloat128 _z3 = v_bf16_min_b(v_bf16_max_b((x3), _cmin), _cmax);                              \
    short128 _e0 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z0, _cm128), SW_RHNE) + _cbias;         \
    short128 _e1 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z1, _cm128), SW_RHNE) + _cbias;         \
    short128 _e2 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z2, _cm128), SW_RHNE) + _cbias;         \
    short128 _e3 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z3, _cm128), SW_RHNE) + _cbias;         \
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
    _r0 = v_bf16_mul_b(_r0, v_bf16_mac_b(_d0, _r0, _c2, SW_NEG));                                \
    _r1 = v_bf16_mul_b(_r1, v_bf16_mac_b(_d1, _r1, _c2, SW_NEG));                                \
    _r2 = v_bf16_mul_b(_r2, v_bf16_mac_b(_d2, _r2, _c2, SW_NEG));                                \
    _r3 = v_bf16_mul_b(_r3, v_bf16_mac_b(_d3, _r3, _c2, SW_NEG));                                \
    (o0) = v_bf16_mul_b((x0), _r0); (o1) = v_bf16_mul_b((x1), _r1);                              \
    (o2) = v_bf16_mul_b((x2), _r2); (o3) = v_bf16_mul_b((x3), _r3);                              \
} while (0)

void main(tensor down_out, tensor row_s, tensor col_s_int,
          tensor out_bf16, tensor out_f8, tensor out_s,
          float scale_mult, int flags) {
    (void)out_f8; (void)out_s;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int do_descale = flags & 1;
    if (do_descale) {
        const float64_pair_t p0 = {
            v_f32_ld_tnsr_b((int5){  0, 0, 0, 0, 0}, col_s_int) * scale_mult,
            v_f32_ld_tnsr_b((int5){ 64, 0, 0, 0, 0}, col_s_int) * scale_mult
        };
        const float64_pair_t p1 = {
            v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, col_s_int) * scale_mult,
            v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, col_s_int) * scale_mult
        };
        const bfloat128 cs0 = v_convert_f32_to_bf16_all_b(p0);
        const bfloat128 cs1 = v_convert_f32_to_bf16_all_b(p1);
        int r = start[1];
        #pragma clang loop unroll(disable)
        for (; r + 1 < end[1]; r += 2) {
            const bfloat128 sr0 = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r + 0, 0, 0, 0}, row_s));
            const bfloat128 sr1 = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r + 1, 0, 0, 0}, row_s));
            const bfloat128 x0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){  0, r + 0, 0, 0, 0}, down_out), v_bf16_mul_b(cs0, sr0));
            const bfloat128 x1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, r + 0, 0, 0, 0}, down_out), v_bf16_mul_b(cs1, sr0));
            const bfloat128 x2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){  0, r + 1, 0, 0, 0}, down_out), v_bf16_mul_b(cs0, sr1));
            const bfloat128 x3 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, r + 1, 0, 0, 0}, down_out), v_bf16_mul_b(cs1, sr1));
            bfloat128 o0, o1, o2, o3;
            SILU4_BF16_128_NEG(x0, x1, x2, x3, o0, o1, o2, o3);
            v_bf16_st_tnsr((int5){  0, r + 0, 0, 0, 0}, out_bf16, o0);
            v_bf16_st_tnsr((int5){128, r + 0, 0, 0, 0}, out_bf16, o1);
            v_bf16_st_tnsr((int5){  0, r + 1, 0, 0, 0}, out_bf16, o2);
            v_bf16_st_tnsr((int5){128, r + 1, 0, 0, 0}, out_bf16, o3);
        }
        if (r < end[1]) {
            const bfloat128 sr0 = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, row_s));
            const bfloat128 x0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){  0, r, 0, 0, 0}, down_out), v_bf16_mul_b(cs0, sr0));
            const bfloat128 x1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, down_out), v_bf16_mul_b(cs1, sr0));
            bfloat128 o0, o1, o2, o3;
            SILU4_BF16_128_NEG(x0, x1, x0, x1, o0, o1, o2, o3);
            v_bf16_st_tnsr((int5){  0, r, 0, 0, 0}, out_bf16, o0);
            v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, out_bf16, o1);
        }
        return;
    }

    const bfloat128 sm = (bfloat128)scale_mult;
    int r = start[1];
    #pragma clang loop unroll(disable)
    for (; r + 1 < end[1]; r += 2) {
        const bfloat128 x0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){  0, r + 0, 0, 0, 0}, down_out), sm);
        const bfloat128 x1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, r + 0, 0, 0, 0}, down_out), sm);
        const bfloat128 x2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){  0, r + 1, 0, 0, 0}, down_out), sm);
        const bfloat128 x3 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, r + 1, 0, 0, 0}, down_out), sm);
        bfloat128 o0, o1, o2, o3;
        SILU4_BF16_128_NEG(x0, x1, x2, x3, o0, o1, o2, o3);
        v_bf16_st_tnsr((int5){  0, r + 0, 0, 0, 0}, out_bf16, o0);
        v_bf16_st_tnsr((int5){128, r + 0, 0, 0, 0}, out_bf16, o1);
        v_bf16_st_tnsr((int5){  0, r + 1, 0, 0, 0}, out_bf16, o2);
        v_bf16_st_tnsr((int5){128, r + 1, 0, 0, 0}, out_bf16, o3);
    }
    if (r < end[1]) {
        const bfloat128 x0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){  0, r, 0, 0, 0}, down_out), sm);
        const bfloat128 x1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, down_out), sm);
        bfloat128 o0, o1, o2, o3;
        SILU4_BF16_128_NEG(x0, x1, x0, x1, o0, o1, o2, o3);
        v_bf16_st_tnsr((int5){  0, r, 0, 0, 0}, out_bf16, o0);
        v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, out_bf16, o1);
    }
}
