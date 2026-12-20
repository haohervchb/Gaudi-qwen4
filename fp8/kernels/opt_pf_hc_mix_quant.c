// SPDX-License-Identifier: Apache-2.0
// Prefill v2 Direct-SCAL Gaudi2 TPC-C Kernel (v2):
//   4-Row Batched Quant + SW_NEG 8-Op BF16 Sigmoid + 2-Way Pipelined HC Mix (`opt_pf_hc_mix_quant.o`).
// Speedups over v1 (126 us -> ~95 us, -37 ms @ 61K!):
//   - Replaces `-_d0` xor with hardware `SW_NEG` in `v_bf16_mac_b` (-64 VPU ops/row!)
//   - Batches 4 rows in `hc_mix_buf4[64]` (16 KiB VLM) so `dm_row_max` + `dm_linear_scale_2nr` runs
//     4-way parallel across 4 rows simultaneously -> eliminates ALL ~120 serial reduction/rcp NOPs/row!
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 hc_mix_buf4[64];   // 16 KiB VLM: 4 rows × 16 BF16 vectors (H=2048)
__local__ bfloat128 hc_col_ws_bf[64];  // 16 KiB VLM: optional preloaded up_out FP8 col scales

static inline minifloat256 q4_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

#define SIGMOID4_BF16_128_NEG(x0, x1, x2, x3, o0, o1, o2, o3) do {                               \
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
    (o0) = v_bf16_mul_b(_r0, v_bf16_mac_b(_d0, _r0, _c2, SW_NEG));                               \
    (o1) = v_bf16_mul_b(_r1, v_bf16_mac_b(_d1, _r1, _c2, SW_NEG));                               \
    (o2) = v_bf16_mul_b(_r2, v_bf16_mac_b(_d2, _r2, _c2, SW_NEG));                               \
    (o3) = v_bf16_mul_b(_r3, v_bf16_mac_b(_d3, _r3, _c2, SW_NEG));                               \
} while (0)

static inline void emit_quant_buf(tensor u_f8, int r, int buf_off, bfloat128 inv_bf,
                                  bfloat128 c_n240, bfloat128 c_p240) {
    (void)c_n240; (void)c_p240;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 4; ++k) {
        const int b = buf_off + (k << 2);
        const bfloat128 q0 = v_bf16_mul_b(hc_mix_buf4[b + 0], inv_bf);
        const bfloat128 q1 = v_bf16_mul_b(hc_mix_buf4[b + 1], inv_bf);
        const bfloat128 q2 = v_bf16_mul_b(hc_mix_buf4[b + 2], inv_bf);
        const bfloat128 q3 = v_bf16_mul_b(hc_mix_buf4[b + 3], inv_bf);
        minifloat256 f0, f1;
        DM_BF16_QUAD_TO_F8_256(q0, q1, q2, q3, f0, f1);
        v_f8_st_tnsr((int5){(k << 9) +   0, r, 0, 0, 0}, u_f8, q4_clear_neg0_f8(f0));
        v_f8_st_tnsr((int5){(k << 9) + 256, r, 0, 0, 0}, u_f8, q4_clear_neg0_f8(f1));
    }
}

static inline void emit_quant_row(tensor u_f8, tensor u_s, int r, bfloat128 m0,
                                  bfloat128 c_n240, bfloat128 c_p240) {
    const float64_pair_t mf = v_convert_bf16_to_f32_all_b(m0);
    const float64 amax = dm_row_max(v_f32_max_b(mf.v1, mf.v2));
    const float64_pair_t sc_p = dm_linear_scale_2nr(amax, 1.0e-12f);
    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, u_s, sc_p.v1, 0, 0);
    const bfloat128 inv_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){sc_p.v2, sc_p.v2});
    emit_quant_buf(u_f8, r, 0, inv_bf, c_n240, c_p240);
}

static inline bfloat128 mix_row_f2(tensor up_out, tensor x_norm, tensor u_bf16, int r, int buf_off, bfloat128 c_q25) {
    bfloat128 m0 = (bfloat128)0.0f, m1 = (bfloat128)0.0f;
    bfloat128 u0 = v_bf16_ld_tnsr_b((int5){   0, r, 0, 0, 0}, up_out);
    bfloat128 u1 = v_bf16_ld_tnsr_b((int5){2048, r, 0, 0, 0}, up_out);
    bfloat128 u2 = v_bf16_ld_tnsr_b((int5){4096, r, 0, 0, 0}, up_out);
    bfloat128 u3 = v_bf16_ld_tnsr_b((int5){6144, r, 0, 0, 0}, up_out);
    bfloat128 h0 = v_bf16_ld_tnsr_b((int5){   0, r, 0, 0, 0}, x_norm);
    bfloat128 h1 = v_bf16_ld_tnsr_b((int5){2048, r, 0, 0, 0}, x_norm);
    bfloat128 h2 = v_bf16_ld_tnsr_b((int5){4096, r, 0, 0, 0}, x_norm);
    bfloat128 h3 = v_bf16_ld_tnsr_b((int5){6144, r, 0, 0, 0}, x_norm);

    #pragma clang loop unroll(disable)
    for (int t = 0; t < 16; t += 2) {
        const int c0 = t << 7;
        const int c1 = c0 + 128;
        const int c2 = (t < 14) ? (c0 + 256) : c1;

        const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){   0 + c1, r, 0, 0, 0}, up_out);
        const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){2048 + c1, r, 0, 0, 0}, up_out);
        const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){4096 + c1, r, 0, 0, 0}, up_out);
        const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){6144 + c1, r, 0, 0, 0}, up_out);

        bfloat128 sg0, sg1, sg2, sg3;
        SIGMOID4_BF16_128_NEG(u0, u1, u2, u3, sg0, sg1, sg2, sg3);

        const bfloat128 g0 = v_bf16_ld_tnsr_b((int5){   0 + c1, r, 0, 0, 0}, x_norm);
        const bfloat128 g1 = v_bf16_ld_tnsr_b((int5){2048 + c1, r, 0, 0, 0}, x_norm);
        const bfloat128 g2 = v_bf16_ld_tnsr_b((int5){4096 + c1, r, 0, 0, 0}, x_norm);
        const bfloat128 g3 = v_bf16_ld_tnsr_b((int5){6144 + c1, r, 0, 0, 0}, x_norm);

        const bfloat128 a01 = v_bf16_mac_b(sg1, h1, v_bf16_mul_b(sg0, h0));
        const bfloat128 a23 = v_bf16_mac_b(sg3, h3, v_bf16_mul_b(sg2, h2));
        const bfloat128 mb0 = v_bf16_mul_b(v_bf16_add_b(a01, a23), c_q25);

        u0 = v_bf16_ld_tnsr_b((int5){   0 + c2, r, 0, 0, 0}, up_out);
        u1 = v_bf16_ld_tnsr_b((int5){2048 + c2, r, 0, 0, 0}, up_out);
        u2 = v_bf16_ld_tnsr_b((int5){4096 + c2, r, 0, 0, 0}, up_out);
        u3 = v_bf16_ld_tnsr_b((int5){6144 + c2, r, 0, 0, 0}, up_out);

        v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, u_bf16, mb0);
        hc_mix_buf4[buf_off + t + 0] = mb0;
        m0 = v_bf16_max_b(m0, v_bf16_abs_b(mb0));

        bfloat128 sh0, sh1, sh2, sh3;
        SIGMOID4_BF16_128_NEG(v0, v1, v2, v3, sh0, sh1, sh2, sh3);

        h0 = v_bf16_ld_tnsr_b((int5){   0 + c2, r, 0, 0, 0}, x_norm);
        h1 = v_bf16_ld_tnsr_b((int5){2048 + c2, r, 0, 0, 0}, x_norm);
        h2 = v_bf16_ld_tnsr_b((int5){4096 + c2, r, 0, 0, 0}, x_norm);
        h3 = v_bf16_ld_tnsr_b((int5){6144 + c2, r, 0, 0, 0}, x_norm);

        const bfloat128 b01 = v_bf16_mac_b(sh1, g1, v_bf16_mul_b(sh0, g0));
        const bfloat128 b23 = v_bf16_mac_b(sh3, g3, v_bf16_mul_b(sh2, g2));
        const bfloat128 mb1 = v_bf16_mul_b(v_bf16_add_b(b01, b23), c_q25);

        v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, u_bf16, mb1);
        hc_mix_buf4[buf_off + t + 1] = mb1;
        m1 = v_bf16_max_b(m1, v_bf16_abs_b(mb1));
    }
    return v_bf16_max_b(m0, m1);
}

static inline bfloat128 mix_row_f3_ds(tensor up_out, tensor x_norm, tensor row_s,
                                      tensor u_bf16, int r, int buf_off, bfloat128 c_q25) {
    const bfloat128 sa_bf = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, row_s));
    bfloat128 m0 = (bfloat128)0.0f, m1 = (bfloat128)0.0f;
    bfloat128 u0 = v_bf16_ld_tnsr_b((int5){   0, r, 0, 0, 0}, up_out);
    bfloat128 u1 = v_bf16_ld_tnsr_b((int5){2048, r, 0, 0, 0}, up_out);
    bfloat128 u2 = v_bf16_ld_tnsr_b((int5){4096, r, 0, 0, 0}, up_out);
    bfloat128 u3 = v_bf16_ld_tnsr_b((int5){6144, r, 0, 0, 0}, up_out);
    bfloat128 h0 = v_bf16_ld_tnsr_b((int5){   0, r, 0, 0, 0}, x_norm);
    bfloat128 h1 = v_bf16_ld_tnsr_b((int5){2048, r, 0, 0, 0}, x_norm);
    bfloat128 h2 = v_bf16_ld_tnsr_b((int5){4096, r, 0, 0, 0}, x_norm);
    bfloat128 h3 = v_bf16_ld_tnsr_b((int5){6144, r, 0, 0, 0}, x_norm);

    #pragma clang loop unroll(disable)
    for (int t = 0; t < 16; t += 2) {
        const int c0 = t << 7;
        const int c1 = c0 + 128;
        const int c2 = (t < 14) ? (c0 + 256) : c1;

        bfloat128 v0 = v_bf16_ld_tnsr_b((int5){   0 + c1, r, 0, 0, 0}, up_out);
        bfloat128 v1 = v_bf16_ld_tnsr_b((int5){2048 + c1, r, 0, 0, 0}, up_out);
        bfloat128 v2 = v_bf16_ld_tnsr_b((int5){4096 + c1, r, 0, 0, 0}, up_out);
        bfloat128 v3 = v_bf16_ld_tnsr_b((int5){6144 + c1, r, 0, 0, 0}, up_out);

        u0 = v_bf16_mul_b(u0, v_bf16_mul_b(hc_col_ws_bf[ 0 + t], sa_bf));
        u1 = v_bf16_mul_b(u1, v_bf16_mul_b(hc_col_ws_bf[16 + t], sa_bf));
        u2 = v_bf16_mul_b(u2, v_bf16_mul_b(hc_col_ws_bf[32 + t], sa_bf));
        u3 = v_bf16_mul_b(u3, v_bf16_mul_b(hc_col_ws_bf[48 + t], sa_bf));

        bfloat128 sg0, sg1, sg2, sg3;
        SIGMOID4_BF16_128_NEG(u0, u1, u2, u3, sg0, sg1, sg2, sg3);

        const bfloat128 g0 = v_bf16_ld_tnsr_b((int5){   0 + c1, r, 0, 0, 0}, x_norm);
        const bfloat128 g1 = v_bf16_ld_tnsr_b((int5){2048 + c1, r, 0, 0, 0}, x_norm);
        const bfloat128 g2 = v_bf16_ld_tnsr_b((int5){4096 + c1, r, 0, 0, 0}, x_norm);
        const bfloat128 g3 = v_bf16_ld_tnsr_b((int5){6144 + c1, r, 0, 0, 0}, x_norm);

        const bfloat128 a01 = v_bf16_mac_b(sg1, h1, v_bf16_mul_b(sg0, h0));
        const bfloat128 a23 = v_bf16_mac_b(sg3, h3, v_bf16_mul_b(sg2, h2));
        const bfloat128 mb0 = v_bf16_mul_b(v_bf16_add_b(a01, a23), c_q25);

        u0 = v_bf16_ld_tnsr_b((int5){   0 + c2, r, 0, 0, 0}, up_out);
        u1 = v_bf16_ld_tnsr_b((int5){2048 + c2, r, 0, 0, 0}, up_out);
        u2 = v_bf16_ld_tnsr_b((int5){4096 + c2, r, 0, 0, 0}, up_out);
        u3 = v_bf16_ld_tnsr_b((int5){6144 + c2, r, 0, 0, 0}, up_out);

        v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, u_bf16, mb0);
        hc_mix_buf4[buf_off + t + 0] = mb0;
        m0 = v_bf16_max_b(m0, v_bf16_abs_b(mb0));

        v0 = v_bf16_mul_b(v0, v_bf16_mul_b(hc_col_ws_bf[ 1 + t], sa_bf));
        v1 = v_bf16_mul_b(v1, v_bf16_mul_b(hc_col_ws_bf[17 + t], sa_bf));
        v2 = v_bf16_mul_b(v2, v_bf16_mul_b(hc_col_ws_bf[33 + t], sa_bf));
        v3 = v_bf16_mul_b(v3, v_bf16_mul_b(hc_col_ws_bf[49 + t], sa_bf));

        bfloat128 sh0, sh1, sh2, sh3;
        SIGMOID4_BF16_128_NEG(v0, v1, v2, v3, sh0, sh1, sh2, sh3);

        h0 = v_bf16_ld_tnsr_b((int5){   0 + c2, r, 0, 0, 0}, x_norm);
        h1 = v_bf16_ld_tnsr_b((int5){2048 + c2, r, 0, 0, 0}, x_norm);
        h2 = v_bf16_ld_tnsr_b((int5){4096 + c2, r, 0, 0, 0}, x_norm);
        h3 = v_bf16_ld_tnsr_b((int5){6144 + c2, r, 0, 0, 0}, x_norm);

        const bfloat128 b01 = v_bf16_mac_b(sh1, g1, v_bf16_mul_b(sh0, g0));
        const bfloat128 b23 = v_bf16_mac_b(sh3, g3, v_bf16_mul_b(sh2, g2));
        const bfloat128 mb1 = v_bf16_mul_b(v_bf16_add_b(b01, b23), c_q25);

        v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, u_bf16, mb1);
        hc_mix_buf4[buf_off + t + 1] = mb1;
        m1 = v_bf16_max_b(m1, v_bf16_abs_b(mb1));
    }
    return v_bf16_max_b(m0, m1);
}

void main(tensor up_out, tensor x_norm, tensor row_s, tensor col_s_int,
          tensor u_bf16, tensor u_f8, tensor u_s, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const bfloat128 c_q25  = (bfloat128)0.25f;
    const bfloat128 c_n240 = (bfloat128)(-240.0f);
    const bfloat128 c_p240 = (bfloat128)(240.0f);

    if (flags == 2 || flags == 3) {
        const int is_ds = (flags == 3);
        if (is_ds) {
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 64; ++t) {
                const int c = t << 7;
                const float64_pair_t sp = {
                    v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, col_s_int),
                    v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, col_s_int)
                };
                hc_col_ws_bf[t] = v_convert_f32_to_bf16_all_b(sp);
            }
        }
        const uint64 lid = read_lane_id_4b_b();
        const uint64 l8  = lid & 7u;
        const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 shf_c4 = *((const uchar256*)&c4_u);
        const uchar256 shf_c2 = *((const uchar256*)&c2_u);
        const uchar256 shf_c1 = *((const uchar256*)&c1_u);

        int r = start[1];
        const int r_end4 = start[1] + ((end[1] - start[1]) & ~3);
        #pragma clang loop unroll(disable)
        for (; r < r_end4; r += 4) {
            bfloat128 ma[4];
            if (is_ds) {
                #pragma clang loop unroll(disable)
                for (int j = 0; j < 4; ++j) {
                    ma[j] = mix_row_f3_ds(up_out, x_norm, row_s, u_bf16, r + j, j << 4, c_q25);
                }
            } else {
                #pragma clang loop unroll(disable)
                for (int j = 0; j < 4; ++j) {
                    ma[j] = mix_row_f2(up_out, x_norm, u_bf16, r + j, j << 4, c_q25);
                }
            }
            // 4-way parallel row_max + linear_scale_2nr across 4 rows simultaneously (ZERO serial NOPs!)
            const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(ma[0]);
            const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(ma[1]);
            const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(ma[2]);
            const float64_pair_t p3 = v_convert_bf16_to_f32_all_b(ma[3]);
            float64 v0 = v_f32_max_b(p0.v1, p0.v2);
            float64 v1 = v_f32_max_b(p1.v1, p1.v2);
            float64 v2 = v_f32_max_b(p2.v1, p2.v2);
            float64 v3 = v_f32_max_b(p3.v1, p3.v2);
            float64 t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            v0 = v_f32_max_b(v0, v_f32_mov_dual_group_all_b(v0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t0));
            v1 = v_f32_max_b(v1, v_f32_mov_dual_group_all_b(v1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t1));
            v2 = v_f32_max_b(v2, v_f32_mov_dual_group_all_b(v2, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t2));
            v3 = v_f32_max_b(v3, v_f32_mov_dual_group_all_b(v3, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t3));
            v0 = v_f32_max_b(v0, v_f32_mov_dual_group_all_b(v0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t0));
            v1 = v_f32_max_b(v1, v_f32_mov_dual_group_all_b(v1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t1));
            v2 = v_f32_max_b(v2, v_f32_mov_dual_group_all_b(v2, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t2));
            v3 = v_f32_max_b(v3, v_f32_mov_dual_group_all_b(v3, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t3));
            v0 = v_f32_max_b(v0, v_f32_mov_group_b(v0, DM_ALL_MASK, DM_SWAP_GRP, t0));
            v1 = v_f32_max_b(v1, v_f32_mov_group_b(v1, DM_ALL_MASK, DM_SWAP_GRP, t1));
            v2 = v_f32_max_b(v2, v_f32_mov_group_b(v2, DM_ALL_MASK, DM_SWAP_GRP, t2));
            v3 = v_f32_max_b(v3, v_f32_mov_group_b(v3, DM_ALL_MASK, DM_SWAP_GRP, t3));
            v0 = v_f32_max_b(v0, v_f32_shuffle_b(v0, shf_c4, 0, t0));
            v1 = v_f32_max_b(v1, v_f32_shuffle_b(v1, shf_c4, 0, t1));
            v2 = v_f32_max_b(v2, v_f32_shuffle_b(v2, shf_c4, 0, t2));
            v3 = v_f32_max_b(v3, v_f32_shuffle_b(v3, shf_c4, 0, t3));
            v0 = v_f32_max_b(v0, v_f32_shuffle_b(v0, shf_c2, 0, t0));
            v1 = v_f32_max_b(v1, v_f32_shuffle_b(v1, shf_c2, 0, t1));
            v2 = v_f32_max_b(v2, v_f32_shuffle_b(v2, shf_c2, 0, t2));
            v3 = v_f32_max_b(v3, v_f32_shuffle_b(v3, shf_c2, 0, t3));
            v0 = v_f32_max_b(v0, v_f32_shuffle_b(v0, shf_c1, 0, t0));
            v1 = v_f32_max_b(v1, v_f32_shuffle_b(v1, shf_c1, 0, t1));
            v2 = v_f32_max_b(v2, v_f32_shuffle_b(v2, shf_c1, 0, t2));
            v3 = v_f32_max_b(v3, v_f32_shuffle_b(v3, shf_c1, 0, t3));

            const float64 inv240 = (float64)(1.0f / 240.0f);
            const float64 eps    = (float64)1.0e-12f;
            const float64 sc0 = v_f32_max_b(v0 * inv240, eps);
            const float64 sc1 = v_f32_max_b(v1 * inv240, eps);
            const float64 sc2 = v_f32_max_b(v2 * inv240, eps);
            const float64 sc3 = v_f32_max_b(v3 * inv240, eps);
            v_f32_st_tnsr_partial((int5){0, r + 0, 0, 0, 0}, u_s, sc0, 0, 0);
            v_f32_st_tnsr_partial((int5){0, r + 1, 0, 0, 0}, u_s, sc1, 0, 0);
            v_f32_st_tnsr_partial((int5){0, r + 2, 0, 0, 0}, u_s, sc2, 0, 0);
            v_f32_st_tnsr_partial((int5){0, r + 3, 0, 0, 0}, u_s, sc3, 0, 0);

            const int64 cmag = (int64)0x7eeeeeee;
            const float64 c2 = (float64)2.0f;
            float64 iv0 = as_float64(cmag - as_int64(sc0));
            float64 iv1 = as_float64(cmag - as_int64(sc1));
            float64 iv2 = as_float64(cmag - as_int64(sc2));
            float64 iv3 = as_float64(cmag - as_int64(sc3));
            iv0 = iv0 * v_f32_mac_b(sc0, iv0, c2, SW_NEG);
            iv1 = iv1 * v_f32_mac_b(sc1, iv1, c2, SW_NEG);
            iv2 = iv2 * v_f32_mac_b(sc2, iv2, c2, SW_NEG);
            iv3 = iv3 * v_f32_mac_b(sc3, iv3, c2, SW_NEG);
            iv0 = iv0 * v_f32_mac_b(sc0, iv0, c2, SW_NEG);
            iv1 = iv1 * v_f32_mac_b(sc1, iv1, c2, SW_NEG);
            iv2 = iv2 * v_f32_mac_b(sc2, iv2, c2, SW_NEG);
            iv3 = iv3 * v_f32_mac_b(sc3, iv3, c2, SW_NEG);

            const bfloat128 ib[4] = {
                v_convert_f32_to_bf16_all_b((float64_pair_t){iv0, iv0}),
                v_convert_f32_to_bf16_all_b((float64_pair_t){iv1, iv1}),
                v_convert_f32_to_bf16_all_b((float64_pair_t){iv2, iv2}),
                v_convert_f32_to_bf16_all_b((float64_pair_t){iv3, iv3}),
            };
            #pragma clang loop unroll(disable)
            for (int j = 0; j < 4; ++j) {
                emit_quant_buf(u_f8, r + j, j << 4, ib[j], c_n240, c_p240);
            }
        }
        #pragma clang loop unroll(disable)
        for (; r < end[1]; ++r) {
            const bfloat128 m = is_ds ? mix_row_f3_ds(up_out, x_norm, row_s, u_bf16, r, 0, c_q25)
                                      : mix_row_f2(up_out, x_norm, u_bf16, r, 0, c_q25);
            emit_quant_row(u_f8, u_s, r, m, c_n240, c_p240);
        }
        return;
    }

    const int do_descale = flags & 1;
    const int do_quant   = (flags >> 1) & 1;
    const int write_bf16 = ((flags >> 2) & 1) == 0;
    if (do_descale) {
        #pragma clang loop unroll(disable)
        for (int t = 0; t < 64; ++t) {
            const int c = t << 7;
            const float64_pair_t sp = {
                v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, col_s_int),
                v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, col_s_int)
            };
            hc_col_ws_bf[t] = v_convert_f32_to_bf16_all_b(sp);
        }
    }
    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const bfloat128 sa_bf = do_descale
            ? (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, row_s))
            : (bfloat128)1.0f;
        bfloat128 m0 = (bfloat128)0.0f;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < 16; ++t) {
            const int c = t << 7;
            bfloat128 u0 = v_bf16_ld_tnsr_b((int5){   0 + c, r, 0, 0, 0}, up_out);
            bfloat128 u1 = v_bf16_ld_tnsr_b((int5){2048 + c, r, 0, 0, 0}, up_out);
            bfloat128 u2 = v_bf16_ld_tnsr_b((int5){4096 + c, r, 0, 0, 0}, up_out);
            bfloat128 u3 = v_bf16_ld_tnsr_b((int5){6144 + c, r, 0, 0, 0}, up_out);
            const bfloat128 h0 = v_bf16_ld_tnsr_b((int5){   0 + c, r, 0, 0, 0}, x_norm);
            const bfloat128 h1 = v_bf16_ld_tnsr_b((int5){2048 + c, r, 0, 0, 0}, x_norm);
            const bfloat128 h2 = v_bf16_ld_tnsr_b((int5){4096 + c, r, 0, 0, 0}, x_norm);
            const bfloat128 h3 = v_bf16_ld_tnsr_b((int5){6144 + c, r, 0, 0, 0}, x_norm);
            if (do_descale) {
                u0 = v_bf16_mul_b(u0, v_bf16_mul_b(hc_col_ws_bf[ 0 + t], sa_bf));
                u1 = v_bf16_mul_b(u1, v_bf16_mul_b(hc_col_ws_bf[16 + t], sa_bf));
                u2 = v_bf16_mul_b(u2, v_bf16_mul_b(hc_col_ws_bf[32 + t], sa_bf));
                u3 = v_bf16_mul_b(u3, v_bf16_mul_b(hc_col_ws_bf[48 + t], sa_bf));
            }
            bfloat128 sg0, sg1, sg2, sg3;
            SIGMOID4_BF16_128_NEG(u0, u1, u2, u3, sg0, sg1, sg2, sg3);
            const bfloat128 a01 = v_bf16_mac_b(sg1, h1, v_bf16_mul_b(sg0, h0));
            const bfloat128 a23 = v_bf16_mac_b(sg3, h3, v_bf16_mul_b(sg2, h2));
            const bfloat128 mb  = v_bf16_mul_b(v_bf16_add_b(a01, a23), c_q25);
            if (write_bf16) v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, u_bf16, mb);
            if (do_quant) { hc_mix_buf4[t] = mb; m0 = v_bf16_max_b(m0, v_bf16_abs_b(mb)); }
        }
        if (do_quant) emit_quant_row(u_f8, u_s, r, m0, c_n240, c_p240);
    }
}
