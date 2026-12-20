// SPDX-License-Identifier: Apache-2.0
// Prefill v4 Track B Direct-SCAL Gaudi2 TPC-C Kernel:
//   Fused Shared-Expert SwiGLU -> Gaudi2-Safe FP8 `sh_act_f8 [512, T]` + `sh_act_s [T]` (`opt_pf_v4_moe_sh_f8.o`).
//
// Reads `x [2048, T]`, `sh_gate_w [2048]`, `sh_gu [1024, T]`, `x_s [T]`, `sh_w13_s_int [1024]`,
// computes `sigmoid(x @ sh_gate_w) * SwiGLU(sh_gu * x_s * sh_w13_s_int)` in registers,
// and emits Gaudi2-safe FP8 `sh_act_f8 [512, T]` + 256B-packed `sh_act_s [T]` in 1 SINGLE PASS!
// (Or BF16 `sh_act [512, T]` when `out_f8 == 0` for clean A/B benchmarking!)
//
// Tensors (7, dim 0 fastest):
//   0 x            BF16 [2048, T]
//   1 sh_gate_w    F32  [2048]
//   2 sh_gu        BF16 [1024, T]
//   3 x_s          F32  [1, T]
//   4 sh_w13_s_int F32  [1024]
//   5 sh_act_out   F8   [512, T]   (when flags & 1) OR BF16 [512, T] (when !(flags & 1))
//   6 sh_act_s     F32  [T]        (written iff flags & 1)
// Scalar SRFs (1):
//   S0 int flags   (bit 0: out_f8; bit 1: do_sh_ds)
// Index space: dim 1 = group g in [0 .. ceil(T / 64)) -> add_tpc(..., (T + 63) / 64, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 sh4_gw_bf[16];  // 4 KiB VLM: BF16 sh_gate_w [2048]
__local__ bfloat128 sh4_ws_bf[8];   // 2 KiB VLM: BF16 sh_w13_s_int [1024]

static inline minifloat256 sh4_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

#define SH4_ROW_SUM2(a, b, c4, c2, c1) do {                                                      \
    (a) += v_f32_mov_dual_group_all_b((a), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (a));             \
    (b) += v_f32_mov_dual_group_all_b((b), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (b));             \
    (a) += v_f32_mov_dual_group_all_b((a), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (a));             \
    (b) += v_f32_mov_dual_group_all_b((b), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (b));             \
    (a) += v_f32_mov_group_b((a), DM_ALL_MASK, DM_SWAP_GRP, (a));                                \
    (b) += v_f32_mov_group_b((b), DM_ALL_MASK, DM_SWAP_GRP, (b));                                \
    (a) += v_f32_shuffle_b((a), (c4), 0, (a)); (b) += v_f32_shuffle_b((b), (c4), 0, (b));        \
    (a) += v_f32_shuffle_b((a), (c2), 0, (a)); (b) += v_f32_shuffle_b((b), (c2), 0, (b));        \
    (a) += v_f32_shuffle_b((a), (c1), 0, (a)); (b) += v_f32_shuffle_b((b), (c1), 0, (b));        \
} while (0)

#define SH4_SILU4_FAST(x0, x1, x2, x3, o0, o1, o2, o3) do {                                      \
    const bfloat128 _cmin = (bfloat128)(-80.0f), _cmax = (bfloat128)80.0f;                       \
    const bfloat128 _cm128 = (bfloat128)(-184.664965f);                                          \
    const bfloat128 _c1 = (bfloat128)1.0f, _c2 = (bfloat128)2.0f;                                \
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

#define SH4_EXP2_2WAY(t0, t1, o0, o1) do {                                                       \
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

static inline float64 sh4_quant_store_512(bfloat128 p0, bfloat128 p1, bfloat128 p2, bfloat128 p3,
                                          tensor out_f8, int r, uchar256 c4, uchar256 c2, uchar256 c1) {
    const bfloat128 mb = v_bf16_max_b(v_bf16_max_b(v_bf16_abs_b(p0), v_bf16_abs_b(p1)),
                                      v_bf16_max_b(v_bf16_abs_b(p2), v_bf16_abs_b(p3)));
    const float64_pair_t mp = v_convert_bf16_to_f32_all_b(mb);
    float64 am = v_f32_max_b(mp.v1, mp.v2);
    am = v_f32_max_b(am, v_f32_mov_dual_group_all_b(am, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, am));
    am = v_f32_max_b(am, v_f32_mov_dual_group_all_b(am, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, am));
    am = v_f32_max_b(am, v_f32_mov_group_b(am, DM_ALL_MASK, DM_SWAP_GRP, am));
    am = v_f32_max_b(am, v_f32_shuffle_b(am, c4, 0, am));
    am = v_f32_max_b(am, v_f32_shuffle_b(am, c2, 0, am));
    am = v_f32_max_b(am, v_f32_shuffle_b(am, c1, 0, am));
    const float64 sc = v_f32_max_b(am, 1.0e-12f) * as_float64((int64)0x3b888889);
    float64 isc = as_float64((int64)0x7ef311c3 - as_int64(sc));
    isc = isc * v_f32_mac_b(sc, isc, (float64)2.0f, SW_NEG);
    isc = isc * v_f32_mac_b(sc, isc, (float64)2.0f, SW_NEG);
    const bfloat128 inv_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){isc, isc});
    minifloat256 f0, f1;
    DM_BF16_QUAD_TO_F8_256(v_bf16_mul_b(p0, inv_bf), v_bf16_mul_b(p1, inv_bf),
                           v_bf16_mul_b(p2, inv_bf), v_bf16_mul_b(p3, inv_bf), f0, f1);
    v_f8_st_tnsr((int5){  0, r, 0, 0, 0}, out_f8, sh4_clear_neg0_f8(f0));
    v_f8_st_tnsr((int5){256, r, 0, 0, 0}, out_f8, sh4_clear_neg0_f8(f1));
    return sc;
}

void main(tensor x, tensor sh_gate_w, tensor sh_gu, tensor x_s, tensor sh_w13_s_int,
          tensor sh_act_out, tensor sh_act_s, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int out_f8   = flags & 1;
    const int do_sh_ds = (flags >> 1) & 1;
    const int T        = get_dim_size(x, 1);

    const uint64 lid = read_lane_id_4b_b();
    const int64 lid_i = *((const int64*)&lid);
    const uint64 l8 = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4_u);
    const uchar256 c2 = *((const uchar256*)&c2_u);
    const uchar256 c1 = *((const uchar256*)&c1_u);

    const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
    const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
    const int64 pick_hi = (int64)((lid >> 2) & 1u);
    #pragma clang loop unroll(disable)
    for (int t = 0; t < 16; ++t) {
        const int c = t << 7;
        const float64_pair_t p = dm_deinterleave_f32_128(
            v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, sh_gate_w),
            v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, sh_gate_w), shuf_eo, pick_hi);
        sh4_gw_bf[t] = v_convert_f32_to_bf16_all_b(p);
    }
    if (do_sh_ds) {
        #pragma clang loop unroll(disable)
        for (int t = 0; t < 8; ++t) {
            const int c = t << 7;
            sh4_ws_bf[t] = v_convert_f32_to_bf16_all_b((float64_pair_t){
                v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, sh_w13_s_int),
                v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, sh_w13_s_int)
            });
        }
    }

    const float128 zf = {0.0f, 0.0f};
    #pragma clang loop unroll(disable)
    for (int g = start[1]; g < end[1]; ++g) {
        const int r_base = g << 6;
        const int n_rem = T - r_base;
        if (n_rem <= 0) continue;
        const int n_here = (n_rem >= 64) ? 64 : n_rem;
        float64 sc_vec = 0.0f;

        #pragma clang loop unroll(disable)
        for (int ri = 0; ri < n_here; ri += 2) {
            const int r0 = r_base + ri;
            const int has2 = (ri + 1 < n_here);
            const int r1 = has2 ? (r0 + 1) : r0;

            float128 a0 = zf, a1 = zf, b0 = zf, b1 = zf;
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
                const bfloat128 w0 = sh4_gw_bf[t + 0], w1 = sh4_gw_bf[t + 1];
                a0 = v_bf16_mac_acc32_b(xa0, w0, a0, (e_no_negation) << 1);
                b0 = v_bf16_mac_acc32_b(xb0, w0, b0, (e_no_negation) << 1);
                a1 = v_bf16_mac_acc32_b(xa1, w1, a1, (e_no_negation) << 1);
                b1 = v_bf16_mac_acc32_b(xb1, w1, b1, (e_no_negation) << 1);
                xa0 = nxa0; xa1 = nxa1; xb0 = nxb0; xb1 = nxb1;
            }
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
            SH4_ROW_SUM2(da, db, c4, c2, c1);
            float64 ea, eb;
            SH4_EXP2_2WAY(v_f32_min_b(v_f32_max_b(da, -87.0f), 87.0f) * (-1.4426950408889634f),
                          v_f32_min_b(v_f32_max_b(db, -87.0f), 87.0f) * (-1.4426950408889634f), ea, eb);
            const float64 dsa = 1.0f + ea, dsb = 1.0f + eb;
            float64 rga = as_float64((int64)0x7ef311c3 - as_int64(dsa));
            float64 rgb = as_float64((int64)0x7ef311c3 - as_int64(dsb));
            rga = rga * v_f32_mac_b(dsa, rga, (float64)2.0f, SW_NEG); rgb = rgb * v_f32_mac_b(dsb, rgb, (float64)2.0f, SW_NEG);
            rga = rga * v_f32_mac_b(dsa, rga, (float64)2.0f, SW_NEG); rgb = rgb * v_f32_mac_b(dsb, rgb, (float64)2.0f, SW_NEG);
            const bfloat128 gsc0 = v_convert_f32_to_bf16_all_b((float64_pair_t){rga, rga});
            const bfloat128 gsc1 = v_convert_f32_to_bf16_all_b((float64_pair_t){rgb, rgb});

            const bfloat128 xs0 = do_sh_ds ? (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0, 0, 0, 0}, x_s)) : (bfloat128)1.0f;
            const bfloat128 xs1 = do_sh_ds ? (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, 0, 0, 0}, x_s)) : (bfloat128)1.0f;

            if (do_sh_ds) {
                g0 = v_bf16_mul_b(g0, v_bf16_mul_b(sh4_ws_bf[0], xs0));
                g1 = v_bf16_mul_b(g1, v_bf16_mul_b(sh4_ws_bf[1], xs0));
                g2 = v_bf16_mul_b(g2, v_bf16_mul_b(sh4_ws_bf[2], xs0));
                g3 = v_bf16_mul_b(g3, v_bf16_mul_b(sh4_ws_bf[3], xs0));
                u0 = v_bf16_mul_b(u0, v_bf16_mul_b(sh4_ws_bf[4], xs0));
                u1 = v_bf16_mul_b(u1, v_bf16_mul_b(sh4_ws_bf[5], xs0));
                u2 = v_bf16_mul_b(u2, v_bf16_mul_b(sh4_ws_bf[6], xs0));
                u3 = v_bf16_mul_b(u3, v_bf16_mul_b(sh4_ws_bf[7], xs0));
            }
            bfloat128 h0 = v_bf16_ld_tnsr_b((int5){  0, r1, 0, 0, 0}, sh_gu);
            bfloat128 h1 = v_bf16_ld_tnsr_b((int5){128, r1, 0, 0, 0}, sh_gu);
            bfloat128 h2 = v_bf16_ld_tnsr_b((int5){256, r1, 0, 0, 0}, sh_gu);
            bfloat128 h3 = v_bf16_ld_tnsr_b((int5){384, r1, 0, 0, 0}, sh_gu);
            bfloat128 s0, s1, s2, s3;
            SH4_SILU4_FAST(g0, g1, g2, g3, s0, s1, s2, s3);
            const bfloat128 o0 = v_bf16_mul_b(v_bf16_mul_b(s0, u0), gsc0);
            const bfloat128 o1 = v_bf16_mul_b(v_bf16_mul_b(s1, u1), gsc0);
            const bfloat128 o2 = v_bf16_mul_b(v_bf16_mul_b(s2, u2), gsc0);
            const bfloat128 o3 = v_bf16_mul_b(v_bf16_mul_b(s3, u3), gsc0);
            if (out_f8) {
                const float64 sc0 = sh4_quant_store_512(o0, o1, o2, o3, sh_act_out, r0, c4, c2, c1);
                sc_vec = v_f32_sel_eq_i32_b(lid_i, ri, sc0, sc_vec);
            } else {
                v_bf16_st_tnsr((int5){  0, r0, 0, 0, 0}, sh_act_out, o0);
                v_bf16_st_tnsr((int5){128, r0, 0, 0, 0}, sh_act_out, o1);
                v_bf16_st_tnsr((int5){256, r0, 0, 0, 0}, sh_act_out, o2);
                v_bf16_st_tnsr((int5){384, r0, 0, 0, 0}, sh_act_out, o3);
            }

            if (has2) {
                bfloat128 v0 = v_bf16_ld_tnsr_b((int5){512, r1, 0, 0, 0}, sh_gu);
                bfloat128 v1 = v_bf16_ld_tnsr_b((int5){640, r1, 0, 0, 0}, sh_gu);
                bfloat128 v2 = v_bf16_ld_tnsr_b((int5){768, r1, 0, 0, 0}, sh_gu);
                bfloat128 v3 = v_bf16_ld_tnsr_b((int5){896, r1, 0, 0, 0}, sh_gu);
                if (do_sh_ds) {
                    h0 = v_bf16_mul_b(h0, v_bf16_mul_b(sh4_ws_bf[0], xs1));
                    h1 = v_bf16_mul_b(h1, v_bf16_mul_b(sh4_ws_bf[1], xs1));
                    h2 = v_bf16_mul_b(h2, v_bf16_mul_b(sh4_ws_bf[2], xs1));
                    h3 = v_bf16_mul_b(h3, v_bf16_mul_b(sh4_ws_bf[3], xs1));
                    v0 = v_bf16_mul_b(v0, v_bf16_mul_b(sh4_ws_bf[4], xs1));
                    v1 = v_bf16_mul_b(v1, v_bf16_mul_b(sh4_ws_bf[5], xs1));
                    v2 = v_bf16_mul_b(v2, v_bf16_mul_b(sh4_ws_bf[6], xs1));
                    v3 = v_bf16_mul_b(v3, v_bf16_mul_b(sh4_ws_bf[7], xs1));
                }
                bfloat128 t0, t1, t2, t3;
                SH4_SILU4_FAST(h0, h1, h2, h3, t0, t1, t2, t3);
                const bfloat128 p0 = v_bf16_mul_b(v_bf16_mul_b(t0, v0), gsc1);
                const bfloat128 p1 = v_bf16_mul_b(v_bf16_mul_b(t1, v1), gsc1);
                const bfloat128 p2 = v_bf16_mul_b(v_bf16_mul_b(t2, v2), gsc1);
                const bfloat128 p3 = v_bf16_mul_b(v_bf16_mul_b(t3, v3), gsc1);
                if (out_f8) {
                    const float64 sc1 = sh4_quant_store_512(p0, p1, p2, p3, sh_act_out, r1, c4, c2, c1);
                    sc_vec = v_f32_sel_eq_i32_b(lid_i, ri + 1, sc1, sc_vec);
                } else {
                    v_bf16_st_tnsr((int5){  0, r1, 0, 0, 0}, sh_act_out, p0);
                    v_bf16_st_tnsr((int5){128, r1, 0, 0, 0}, sh_act_out, p1);
                    v_bf16_st_tnsr((int5){256, r1, 0, 0, 0}, sh_act_out, p2);
                    v_bf16_st_tnsr((int5){384, r1, 0, 0, 0}, sh_act_out, p3);
                }
            }
        }

        if (out_f8) {
            if (n_here >= 64) {
                v_f32_st_tnsr((int5){r_base, 0, 0, 0, 0}, sh_act_s, sc_vec);
            } else {
                v_f32_st_tnsr_partial((int5){r_base, 0, 0, 0, 0}, sh_act_s, sc_vec, n_here - 1, 0);
            }
        }
    }
}
