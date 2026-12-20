// SPDX-License-Identifier: Apache-2.0
// Prefill-V4 Track A1: Fused SRAM-Tiled HC Mix + Quant + Injection Alpha (`opt_pf_v4_hc_mix_inj.o`)!
//   - Reads SRAM `up_out` [8192, T_tile] and SRAM `x_norm` [8192, T_tile] ONCE!
//   - Simultaneously computes:
//       1) `u_bf16[r, c] = 0.25 * sum_{s=0..3} sigmoid(up_out[r, s*2048+c]) * x_norm[r, s*2048+c]`
//       2) `u_f8[r, c], u_s[r]` (2-row parallel dynamic per-row FP8 E4M3-143 quant!)
//       3) `alpha_out[r, o] = 2.0 * sigmoid(0.25 * dot(x_norm[r], w_inj[o]))` (fused `hc_inj`!)
//   - Eliminates separate `hc_inj` kernel launch, SOB barrier, AND second read of `x_norm`!
//   - VLM usage: `inj_w_vlm[256]` (64 KiB) + `mix_buf2[32]` (8 KiB) = 72 KiB <= 80 KiB VLM!
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 inj_w_vlm[256];  // 64 KiB VLM: [t=0..15][s_in=0..3][s_out=0..3]
__local__ bfloat128 mix_buf2[32];    //  8 KiB VLM: 2 rows x 16 BF16 vectors (H=2048)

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

#define EXP2_F32_2WAY_DEG4(t0, t1, o0, o1) do {                                                  \
    const float64 _a0 = (t0), _a1 = (t1);                                                        \
    const int64 _n0 = v_convert_f32_to_i32_b(_a0, SW_RHNE);                                      \
    const int64 _n1 = v_convert_f32_to_i32_b(_a1, SW_RHNE);                                      \
    const float64 _f0 = _a0 - v_convert_i32_to_f32_b(_n0, 0);                                    \
    const float64 _f1 = _a1 - v_convert_i32_to_f32_b(_n1, 0);                                    \
    const float64 _p0 = (((0.0096181291f * _f0 + 0.0555041087f) * _f0 + 0.2402265070f) * _f0 + 0.6931471806f) * _f0 + 1.0f; \
    const float64 _p1 = (((0.0096181291f * _f1 + 0.0555041087f) * _f1 + 0.2402265070f) * _f1 + 0.6931471806f) * _f1 + 1.0f; \
    const int64 _b0 = (_n0 + 127) << 23, _b1 = (_n1 + 127) << 23;                                \
    (o0) = _p0 * (*((const float64*)&_b0)); (o1) = _p1 * (*((const float64*)&_b1));              \
} while (0)

static inline float64 inj_pack4_sum(float128 d0, float128 d1, float128 d2, float128 d3,
                                    uchar256 sh4, uchar256 sh2, uchar256 sh1) {
    float64 s0 = d0.v1 + d0.v2, s1 = d1.v1 + d1.v2;
    float64 s2 = d2.v1 + d2.v2, s3 = d3.v1 + d3.v2;
    float64 t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    s0 += v_f32_mov_dual_group_all_b(s0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t0);
    s1 += v_f32_mov_dual_group_all_b(s1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t1);
    s2 += v_f32_mov_dual_group_all_b(s2, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t2);
    s3 += v_f32_mov_dual_group_all_b(s3, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t3);
    s0 += v_f32_mov_dual_group_all_b(s0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t0);
    s1 += v_f32_mov_dual_group_all_b(s1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t1);
    s2 += v_f32_mov_dual_group_all_b(s2, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t2);
    s3 += v_f32_mov_dual_group_all_b(s3, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t3);
    float64 s4 = s0;
    s4 = v_f32_mov_dual_group_all_b(s1, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), s4);
    s4 = v_f32_mov_dual_group_all_b(s2, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), s4);
    s4 = v_f32_mov_dual_group_all_b(s3, DM_ALL_MASK, 0, 0, 0, 3, MkWrA(0,0,0,3), s4);
    s4 += v_f32_mov_group_b(s4, DM_ALL_MASK, DM_SWAP_GRP, t0);
    t0 = v_f32_shuffle_b(s4, sh4, 0, t0); s4 += t0;
    t0 = v_f32_shuffle_b(s4, sh2, 0, t0); s4 += t0;
    t0 = v_f32_shuffle_b(s4, sh1, 0, t0); s4 += t0;
    return s4;
}

static inline void inj_store4(float64 ad, int row, int64 lid_i, tensor alpha_out) {
    float64 o4 = ad;
    const float64 a1 = v_f32_mov_dual_group_all_b(ad, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, ad);
    const float64 a2 = v_f32_mov_dual_group_all_b(ad, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, ad);
    const float64 a3 = v_f32_mov_dual_group_all_b(ad, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, ad);
    o4 = v_f32_sel_eq_i32_b(lid_i, 1, a1, o4);
    o4 = v_f32_sel_eq_i32_b(lid_i, 2, a2, o4);
    o4 = v_f32_sel_eq_i32_b(lid_i, 3, a3, o4);
    v_f32_st_tnsr_partial((int5){0, row, 0, 0, 0}, alpha_out, o4, 3, 0);
}

static inline void emit_quant_buf(tensor u_f8, int r, int buf_off, bfloat128 inv_bf,
                                  bfloat128 c_n240, bfloat128 c_p240) {
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 4; ++k) {
        const int b = buf_off + (k << 2);
        const bfloat128 q0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(mix_buf2[b + 0], inv_bf), c_n240), c_p240);
        const bfloat128 q1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(mix_buf2[b + 1], inv_bf), c_n240), c_p240);
        const bfloat128 q2 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(mix_buf2[b + 2], inv_bf), c_n240), c_p240);
        const bfloat128 q3 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(mix_buf2[b + 3], inv_bf), c_n240), c_p240);
        minifloat256 f0, f1;
        DM_BF16_QUAD_TO_F8_256(q0, q1, q2, q3, f0, f1);
        v_f8_st_tnsr((int5){(k << 9) +   0, r, 0, 0, 0}, u_f8, q4_clear_neg0_f8(f0));
        v_f8_st_tnsr((int5){(k << 9) + 256, r, 0, 0, 0}, u_f8, q4_clear_neg0_f8(f1));
    }
}

typedef struct {
    bfloat128 m;
    float64   s;
} mix_inj_res_t;

static inline mix_inj_res_t mix_inj_one_row(tensor up_out, tensor x_norm, tensor u_bf16,
                                            int r, int buf_off, bfloat128 c_q25,
                                            uchar256 shf_c4, uchar256 shf_c2, uchar256 shf_c1) {
    const float128 zf = {0.0f, 0.0f};
    float128 a0 = zf, a1 = zf, a2 = zf, a3 = zf;
    bfloat128 m0 = (bfloat128)0.0f;

    bfloat128 u0 = v_bf16_ld_tnsr_b((int5){   0, r, 0, 0, 0}, up_out);
    bfloat128 u1 = v_bf16_ld_tnsr_b((int5){2048, r, 0, 0, 0}, up_out);
    bfloat128 u2 = v_bf16_ld_tnsr_b((int5){4096, r, 0, 0, 0}, up_out);
    bfloat128 u3 = v_bf16_ld_tnsr_b((int5){6144, r, 0, 0, 0}, up_out);
    bfloat128 h0 = v_bf16_ld_tnsr_b((int5){   0, r, 0, 0, 0}, x_norm);
    bfloat128 h1 = v_bf16_ld_tnsr_b((int5){2048, r, 0, 0, 0}, x_norm);
    bfloat128 h2 = v_bf16_ld_tnsr_b((int5){4096, r, 0, 0, 0}, x_norm);
    bfloat128 h3 = v_bf16_ld_tnsr_b((int5){6144, r, 0, 0, 0}, x_norm);

    #pragma clang loop unroll(disable)
    for (int t = 0; t < 16; ++t) {
        const int c  = t << 7;
        const int cn = (t < 15) ? (c + 128) : c;

        // Pre-issue next tile's SRAM loads while SIGMOID4 + 16x inj MACs execute!
        const bfloat128 nu0 = v_bf16_ld_tnsr_b((int5){   0 + cn, r, 0, 0, 0}, up_out);
        const bfloat128 nu1 = v_bf16_ld_tnsr_b((int5){2048 + cn, r, 0, 0, 0}, up_out);
        const bfloat128 nu2 = v_bf16_ld_tnsr_b((int5){4096 + cn, r, 0, 0, 0}, up_out);
        const bfloat128 nu3 = v_bf16_ld_tnsr_b((int5){6144 + cn, r, 0, 0, 0}, up_out);

        bfloat128 sg0, sg1, sg2, sg3;
        SIGMOID4_BF16_128_NEG(u0, u1, u2, u3, sg0, sg1, sg2, sg3);

        const int wb = t << 4;
        a0 = v_bf16_mac_acc32_b(h0, inj_w_vlm[wb +  0], a0, (e_no_negation) << 1);
        a1 = v_bf16_mac_acc32_b(h0, inj_w_vlm[wb +  1], a1, (e_no_negation) << 1);
        a2 = v_bf16_mac_acc32_b(h0, inj_w_vlm[wb +  2], a2, (e_no_negation) << 1);
        a3 = v_bf16_mac_acc32_b(h0, inj_w_vlm[wb +  3], a3, (e_no_negation) << 1);

        a0 = v_bf16_mac_acc32_b(h1, inj_w_vlm[wb +  4], a0, (e_no_negation) << 1);
        a1 = v_bf16_mac_acc32_b(h1, inj_w_vlm[wb +  5], a1, (e_no_negation) << 1);
        a2 = v_bf16_mac_acc32_b(h1, inj_w_vlm[wb +  6], a2, (e_no_negation) << 1);
        a3 = v_bf16_mac_acc32_b(h1, inj_w_vlm[wb +  7], a3, (e_no_negation) << 1);

        a0 = v_bf16_mac_acc32_b(h2, inj_w_vlm[wb +  8], a0, (e_no_negation) << 1);
        a1 = v_bf16_mac_acc32_b(h2, inj_w_vlm[wb +  9], a1, (e_no_negation) << 1);
        a2 = v_bf16_mac_acc32_b(h2, inj_w_vlm[wb + 10], a2, (e_no_negation) << 1);
        a3 = v_bf16_mac_acc32_b(h2, inj_w_vlm[wb + 11], a3, (e_no_negation) << 1);

        a0 = v_bf16_mac_acc32_b(h3, inj_w_vlm[wb + 12], a0, (e_no_negation) << 1);
        a1 = v_bf16_mac_acc32_b(h3, inj_w_vlm[wb + 13], a1, (e_no_negation) << 1);
        a2 = v_bf16_mac_acc32_b(h3, inj_w_vlm[wb + 14], a2, (e_no_negation) << 1);
        a3 = v_bf16_mac_acc32_b(h3, inj_w_vlm[wb + 15], a3, (e_no_negation) << 1);

        const bfloat128 m01 = v_bf16_mac_b(sg1, h1, v_bf16_mul_b(sg0, h0));
        const bfloat128 m23 = v_bf16_mac_b(sg3, h3, v_bf16_mul_b(sg2, h2));
        const bfloat128 mb  = v_bf16_mul_b(v_bf16_add_b(m01, m23), c_q25);

        const bfloat128 nh0 = v_bf16_ld_tnsr_b((int5){   0 + cn, r, 0, 0, 0}, x_norm);
        const bfloat128 nh1 = v_bf16_ld_tnsr_b((int5){2048 + cn, r, 0, 0, 0}, x_norm);
        const bfloat128 nh2 = v_bf16_ld_tnsr_b((int5){4096 + cn, r, 0, 0, 0}, x_norm);
        const bfloat128 nh3 = v_bf16_ld_tnsr_b((int5){6144 + cn, r, 0, 0, 0}, x_norm);

        v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, u_bf16, mb);
        mix_buf2[buf_off + t] = mb;
        m0 = v_bf16_max_b(m0, v_bf16_abs_b(mb));

        u0 = nu0; u1 = nu1; u2 = nu2; u3 = nu3;
        h0 = nh0; h1 = nh1; h2 = nh2; h3 = nh3;
    }

    mix_inj_res_t res;
    res.m = m0;
    res.s = inj_pack4_sum(a0, a1, a2, a3, shf_c4, shf_c2, shf_c1);
    return res;
}

void main(tensor up_out, tensor x_norm, tensor w_inj,
          tensor u_bf16, tensor u_f8, tensor u_s, tensor alpha_out,
          float in_scale, float out_mult, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int do_quant = (flags >> 1) & 1;

    const uint64 lid = read_lane_id_4b_b();
    const int64 lid_i = (int64)lid;
    const uint64 l8  = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 shf_c4 = *((const uchar256*)&c4_u);
    const uchar256 shf_c2 = *((const uchar256*)&c2_u);
    const uchar256 shf_c1 = *((const uchar256*)&c1_u);

    // Preload w_inj [8192, 4] BF16 -> 64 KiB VLM reordered as [t=0..15][s_in=0..3][s_out=0..3]
    #pragma clang loop unroll(disable)
    for (int t = 0; t < 16; ++t) {
        const int c = t << 7;
        const int wb = t << 4;
        #pragma clang loop unroll(disable)
        for (int s = 0; s < 4; ++s) {
            const int col = (s << 11) + c;
            const int b = wb + (s << 2);
            inj_w_vlm[b + 0] = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, w_inj);
            inj_w_vlm[b + 1] = v_bf16_ld_tnsr_b((int5){col, 1, 0, 0, 0}, w_inj);
            inj_w_vlm[b + 2] = v_bf16_ld_tnsr_b((int5){col, 2, 0, 0, 0}, w_inj);
            inj_w_vlm[b + 3] = v_bf16_ld_tnsr_b((int5){col, 3, 0, 0, 0}, w_inj);
        }
    }

    const bfloat128 c_q25  = (bfloat128)0.25f;
    const bfloat128 c_n240 = (bfloat128)(-240.0f);
    const bfloat128 c_p240 = (bfloat128)240.0f;

    int r = start[1];
    #pragma clang loop unroll(disable)
    for (; r + 1 < end[1]; r += 2) {
        const mix_inj_res_t ra_m = mix_inj_one_row(up_out, x_norm, u_bf16, r + 0,  0, c_q25, shf_c4, shf_c2, shf_c1);
        const mix_inj_res_t rb_m = mix_inj_one_row(up_out, x_norm, u_bf16, r + 1, 16, c_q25, shf_c4, shf_c2, shf_c1);
        const bfloat128 ma = ra_m.m, mb = rb_m.m;
        const float64 sa = ra_m.s, sb = rb_m.s;
        const float64 xa = v_f32_min_b(v_f32_max_b(sa * in_scale, -80.0f), 80.0f);
        const float64 xb = v_f32_min_b(v_f32_max_b(sb * in_scale, -80.0f), 80.0f);
        float64 ea, eb;
        EXP2_F32_2WAY_DEG4(xa * (-1.4426950408889634f), xb * (-1.4426950408889634f), ea, eb);
        const float64 da = 1.0f + ea, db = 1.0f + eb;
        float64 ra = as_float64((int64)0x7ef311c3 - as_int64(da));
        float64 rb = as_float64((int64)0x7ef311c3 - as_int64(db));
        ra = ra * v_f32_mac_b(da, ra, (float64)2.0f, SW_NEG);
        rb = rb * v_f32_mac_b(db, rb, (float64)2.0f, SW_NEG);
        ra = ra * v_f32_mac_b(da, ra, (float64)2.0f, SW_NEG);
        rb = rb * v_f32_mac_b(db, rb, (float64)2.0f, SW_NEG);
        inj_store4(out_mult * ra, r + 0, lid_i, alpha_out);
        inj_store4(out_mult * rb, r + 1, lid_i, alpha_out);

        if (do_quant) {
            const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(ma);
            const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(mb);
            float64 v0 = v_f32_max_b(p0.v1, p0.v2);
            float64 v1 = v_f32_max_b(p1.v1, p1.v2);
            float64 t0 = 0.0f, t1 = 0.0f;
            v0 = v_f32_max_b(v0, v_f32_mov_dual_group_all_b(v0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t0));
            v1 = v_f32_max_b(v1, v_f32_mov_dual_group_all_b(v1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t1));
            v0 = v_f32_max_b(v0, v_f32_mov_dual_group_all_b(v0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t0));
            v1 = v_f32_max_b(v1, v_f32_mov_dual_group_all_b(v1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t1));
            v0 = v_f32_max_b(v0, v_f32_mov_group_b(v0, DM_ALL_MASK, DM_SWAP_GRP, t0));
            v1 = v_f32_max_b(v1, v_f32_mov_group_b(v1, DM_ALL_MASK, DM_SWAP_GRP, t1));
            v0 = v_f32_max_b(v0, v_f32_shuffle_b(v0, shf_c4, 0, t0));
            v1 = v_f32_max_b(v1, v_f32_shuffle_b(v1, shf_c4, 0, t1));
            v0 = v_f32_max_b(v0, v_f32_shuffle_b(v0, shf_c2, 0, t0));
            v1 = v_f32_max_b(v1, v_f32_shuffle_b(v1, shf_c2, 0, t1));
            v0 = v_f32_max_b(v0, v_f32_shuffle_b(v0, shf_c1, 0, t0));
            v1 = v_f32_max_b(v1, v_f32_shuffle_b(v1, shf_c1, 0, t1));
            const float64 sc0 = v_f32_max_b(v0 * (1.0f / 240.0f), 1.0e-12f);
            const float64 sc1 = v_f32_max_b(v1 * (1.0f / 240.0f), 1.0e-12f);
            v_f32_st_tnsr_partial((int5){0, r + 0, 0, 0, 0}, u_s, sc0, 0, 0);
            v_f32_st_tnsr_partial((int5){0, r + 1, 0, 0, 0}, u_s, sc1, 0, 0);
            float64 iv0 = as_float64((int64)0x7eeeeeee - as_int64(sc0));
            float64 iv1 = as_float64((int64)0x7eeeeeee - as_int64(sc1));
            const float64 c2 = 2.0f;
            iv0 = iv0 * v_f32_mac_b(sc0, iv0, c2, SW_NEG); iv1 = iv1 * v_f32_mac_b(sc1, iv1, c2, SW_NEG);
            iv0 = iv0 * v_f32_mac_b(sc0, iv0, c2, SW_NEG); iv1 = iv1 * v_f32_mac_b(sc1, iv1, c2, SW_NEG);
            emit_quant_buf(u_f8, r + 0,  0, v_convert_f32_to_bf16_all_b((float64_pair_t){iv0, iv0}), c_n240, c_p240);
            emit_quant_buf(u_f8, r + 1, 16, v_convert_f32_to_bf16_all_b((float64_pair_t){iv1, iv1}), c_n240, c_p240);
        }
    }
    if (r < end[1]) {
        const mix_inj_res_t ra_m = mix_inj_one_row(up_out, x_norm, u_bf16, r, 0, c_q25, shf_c4, shf_c2, shf_c1);
        const bfloat128 ma = ra_m.m;
        const float64 sa = ra_m.s;
        const float64 xa = v_f32_min_b(v_f32_max_b(sa * in_scale, -80.0f), 80.0f);
        inj_store4(out_mult * dm_rcp(1.0f + dm_exp_f32(-xa)), r, lid_i, alpha_out);
        if (do_quant) {
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(ma);
            const float64 amax = dm_row_max(v_f32_max_b(mf.v1, mf.v2));
            const float64_pair_t sc_p = dm_linear_scale_2nr(amax, 1.0e-12f);
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, u_s, sc_p.v1, 0, 0);
            emit_quant_buf(u_f8, r, 0, v_convert_f32_to_bf16_all_b((float64_pair_t){sc_p.v2, sc_p.v2}), c_n240, c_p240);
        }
    }
}
