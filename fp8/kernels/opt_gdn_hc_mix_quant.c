// SPDX-License-Identifier: Apache-2.0
// Phase 6A R&D (v2): Zero-Branch Software-Pipelined Native BF16-128 HC Branch Mix + 4-Way BF16->FP8 Quant!
// Fixes LLVM basic-block scheduling barrier by hoisting flags outside row loop -> 100% HBM load/SIGMOID4 overlap!
// Tensor & SRF ABI: 100% identical to qwen4_hc_mix_quant.c!
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 hc_mix_buf[16];    //  4 KiB VLM (H=2048)
__local__ bfloat128 hc_col_ws_bf[64];  // 16 KiB VLM (optional preloaded up_out FP8 col scales)

static inline minifloat256 q4_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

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

static inline void emit_quant_row(tensor u_f8, tensor u_s, int r, bfloat128 m0,
                                  bfloat128 c_n240, bfloat128 c_p240) {
    const float64_pair_t mf = v_convert_bf16_to_f32_all_b(m0);
    const float64 amax = dm_row_max(v_f32_max_b(mf.v1, mf.v2));
    const float64_pair_t sc_p = dm_linear_scale_2nr(amax, 1.0e-12f);
    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, u_s, sc_p.v1, 0, 0);
    const bfloat128 inv_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){sc_p.v2, sc_p.v2});
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 4; ++k) {
        const int b = k << 2;
        const bfloat128 q0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(hc_mix_buf[b + 0], inv_bf), c_n240), c_p240);
        const bfloat128 q1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(hc_mix_buf[b + 1], inv_bf), c_n240), c_p240);
        const bfloat128 q2 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(hc_mix_buf[b + 2], inv_bf), c_n240), c_p240);
        const bfloat128 q3 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(hc_mix_buf[b + 3], inv_bf), c_n240), c_p240);
        minifloat256 f0, f1;
        DM_BF16_QUAD_TO_F8_256(q0, q1, q2, q3, f0, f1);
        v_f8_st_tnsr((int5){(k << 9) +   0, r, 0, 0, 0}, u_f8, q4_clear_neg0_f8(f0));
        v_f8_st_tnsr((int5){(k << 9) + 256, r, 0, 0, 0}, u_f8, q4_clear_neg0_f8(f1));
    }
}

void main(tensor up_out, tensor x_norm, tensor row_s, tensor col_s_int,
          tensor u_bf16, tensor u_f8, tensor u_s, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const bfloat128 c_q25  = (bfloat128)0.25f;
    const bfloat128 c_n240 = (bfloat128)(-240.0f);
    const bfloat128 c_p240 = (bfloat128)(240.0f);

    // =========================================================================
    // FAST PATH (flags == 2: BF16 up_out + write u_bf16 + quant u_f8 — 100% of HC1 & HC2!)
    // ZERO branches inside the inner loop + 2-stage software-pipelined loads across rows & tiles!
    // =========================================================================
    if (flags == 2) {
        #pragma clang loop unroll(disable)
        for (int r = start[1]; r < end[1]; ++r) {
            bfloat128 m0 = (bfloat128)0.0f, m1 = (bfloat128)0.0f;

            // Preload tile 0 (up_out + x_norm) — 8 HBM loads in flight simultaneously!
            bfloat128 u0 = v_bf16_ld_tnsr_b((int5){   0, r, 0, 0, 0}, up_out);
            bfloat128 u1 = v_bf16_ld_tnsr_b((int5){2048, r, 0, 0, 0}, up_out);
            bfloat128 u2 = v_bf16_ld_tnsr_b((int5){4096, r, 0, 0, 0}, up_out);
            bfloat128 u3 = v_bf16_ld_tnsr_b((int5){6144, r, 0, 0, 0}, up_out);
            bfloat128 h0 = v_bf16_ld_tnsr_b((int5){   0, r, 0, 0, 0}, x_norm);
            bfloat128 h1 = v_bf16_ld_tnsr_b((int5){2048, r, 0, 0, 0}, x_norm);
            bfloat128 h2 = v_bf16_ld_tnsr_b((int5){4096, r, 0, 0, 0}, x_norm);
            bfloat128 h3 = v_bf16_ld_tnsr_b((int5){6144, r, 0, 0, 0}, x_norm);

            // Process 2 tiles (256 output cols) per iteration so epilogue MACs & stores overlap 100% with SIGMOID4!
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 16; t += 2) {
                const int c0 = t << 7;
                const int c1 = c0 + 128;
                const int c2 = (t < 14) ? (c0 + 256) : c1;

                // Issue tile t+1 loads BEFORE SIGMOID4(t) (zero branches -> stays in Load slot during SIGMOID4!)
                const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){   0 + c1, r, 0, 0, 0}, up_out);
                const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){2048 + c1, r, 0, 0, 0}, up_out);
                const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){4096 + c1, r, 0, 0, 0}, up_out);
                const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){6144 + c1, r, 0, 0, 0}, up_out);

                bfloat128 sg0, sg1, sg2, sg3;
                SIGMOID4_BF16_128(u0, u1, u2, u3, sg0, sg1, sg2, sg3);

                const bfloat128 g0 = v_bf16_ld_tnsr_b((int5){   0 + c1, r, 0, 0, 0}, x_norm);
                const bfloat128 g1 = v_bf16_ld_tnsr_b((int5){2048 + c1, r, 0, 0, 0}, x_norm);
                const bfloat128 g2 = v_bf16_ld_tnsr_b((int5){4096 + c1, r, 0, 0, 0}, x_norm);
                const bfloat128 g3 = v_bf16_ld_tnsr_b((int5){6144 + c1, r, 0, 0, 0}, x_norm);

                const bfloat128 a01 = v_bf16_mac_b(sg1, h1, v_bf16_mul_b(sg0, h0));
                const bfloat128 a23 = v_bf16_mac_b(sg3, h3, v_bf16_mul_b(sg2, h2));
                const bfloat128 mb0 = v_bf16_mul_b(v_bf16_add_b(a01, a23), c_q25);

                // Prefetch next pair's tile t+2 up_out BEFORE SIGMOID4(t+1)!
                u0 = v_bf16_ld_tnsr_b((int5){   0 + c2, r, 0, 0, 0}, up_out);
                u1 = v_bf16_ld_tnsr_b((int5){2048 + c2, r, 0, 0, 0}, up_out);
                u2 = v_bf16_ld_tnsr_b((int5){4096 + c2, r, 0, 0, 0}, up_out);
                u3 = v_bf16_ld_tnsr_b((int5){6144 + c2, r, 0, 0, 0}, up_out);

                v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, u_bf16, mb0);
                hc_mix_buf[t + 0] = mb0;
                m0 = v_bf16_max_b(m0, v_bf16_abs_b(mb0));

                bfloat128 sh0, sh1, sh2, sh3;
                SIGMOID4_BF16_128(v0, v1, v2, v3, sh0, sh1, sh2, sh3);

                h0 = v_bf16_ld_tnsr_b((int5){   0 + c2, r, 0, 0, 0}, x_norm);
                h1 = v_bf16_ld_tnsr_b((int5){2048 + c2, r, 0, 0, 0}, x_norm);
                h2 = v_bf16_ld_tnsr_b((int5){4096 + c2, r, 0, 0, 0}, x_norm);
                h3 = v_bf16_ld_tnsr_b((int5){6144 + c2, r, 0, 0, 0}, x_norm);

                const bfloat128 b01 = v_bf16_mac_b(sh1, g1, v_bf16_mul_b(sh0, g0));
                const bfloat128 b23 = v_bf16_mac_b(sh3, g3, v_bf16_mul_b(sh2, g2));
                const bfloat128 mb1 = v_bf16_mul_b(v_bf16_add_b(b01, b23), c_q25);

                v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, u_bf16, mb1);
                hc_mix_buf[t + 1] = mb1;
                m1 = v_bf16_max_b(m1, v_bf16_abs_b(mb1));
            }
            emit_quant_row(u_f8, u_s, r, v_bf16_max_b(m0, m1), c_n240, c_p240);
        }
        return;
    }

    // Generic fallback path (do_descale / skip_bf16 / no_quant)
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
            SIGMOID4_BF16_128(u0, u1, u2, u3, sg0, sg1, sg2, sg3);
            const bfloat128 a01 = v_bf16_mac_b(sg1, h1, v_bf16_mul_b(sg0, h0));
            const bfloat128 a23 = v_bf16_mac_b(sg3, h3, v_bf16_mul_b(sg2, h2));
            const bfloat128 mb  = v_bf16_mul_b(v_bf16_add_b(a01, a23), c_q25);
            if (write_bf16) v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, u_bf16, mb);
            if (do_quant) { hc_mix_buf[t] = mb; m0 = v_bf16_max_b(m0, v_bf16_abs_b(mb)); }
        }
        if (do_quant) emit_quant_row(u_f8, u_s, r, m0, c_n240, c_p240);
    }
}
