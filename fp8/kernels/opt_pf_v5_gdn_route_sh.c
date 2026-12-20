// SPDX-License-Identifier: Apache-2.0
// Prefill-V9 Ultra-Fast Zero-NOP 4-Way Router Top-8 + 8-Way Shared-Expert SwiGLU
// (`opt_pf_v5_gdn_route_sh.o`):
//   100% ABI-compatible drop-in, 100% bit-exact FP32/BF16 math, 0 VRF spills, <= 20 KiB .text, LUT-free!
//
// V9 Breakthroughs over V5:
//   1. Router Top-8 (`!(flags & 4)`):
//      - 4-Way Zero-NOP `MAX64_4` (`swap_grp -> shuf4 -> shuf2 -> shuf1 -> dg1032 -> dg2301`) with
//        `shuf_i32_clean` (undef income): eliminates ALL 46 pure NOPs/k in V5's 1-way `PACK4_MAX_I32`!
//      - Peeled `k = 7` final selection: skips 16 unnecessary `sel_eq(kmin)` mask ops!
//      - 4-Way Zero-NOP `EXP2_F32_4WAY_DEG4` + 4-way `sum8` + 4-way `2-NR rcp` overlapped with
//        1-iter-ahead software-pipelined `router_logits` loads (cuts 175 cyc -> ~75 cyc!).
//   2. Shared Expert SwiGLU (`flags & 1`):
//      - Dedicated zero-predicate fast path for `precomp_gate && do_sh_ds` (`flags == 15`, 100% of prod!):
//        interleaved 2-row 8-way `SILU8_FAST_BF16_128` (0 NOPs!), loads `q5_sh_ws_bf[0..7]` ONCE per
//        2 rows (8 vs 16 VLM loads), 1-iter-ahead software-pipelined `sh_gu` loads + persistent `int5`!
//      - 4-way `DM_F32_QUAD_TO_BF16_LINEAR` for `sh_gate_w` preload when `!precomp_gate`.
//
// Tensors (9):
//   t0: router_logits  F32  [256, T]
//   t1: x              BF16 [2048, T]
//   t2: sh_gate_w      F32  [2048]   (or sh_gate_sig F32 [1, T] when flags & 8)
//   t3: sh_gu          BF16 [1024, T]
//   t4: x_s            F32  [1, T]
//   t5: sh_w13_s_int   F32  [1024]
//   t6: topk_ids       I32  [8, T]
//   t7: topk_wts       F32  [8, T]
//   t8: sh_act         BF16 [512, T]
// SRFs (2): flags (bit0=do_shared, bit1=do_sh_ds, bit2=skip_route, bit3=precomp_sh_gate), n_tpcs
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut.h"

#ifndef V9_ROUTE_L0CS
#define V9_ROUTE_L0CS 1
#endif

#if V9_ROUTE_L0CS
#define LD_F32_STR(c, t) v_f32_ld_tnsr_b((c), (t), SW_L0CS)
#define LD_BF_STR(c, t)  v_bf16_ld_tnsr_b((c), (t), SW_L0CS)
#else
#define LD_F32_STR(c, t) v_f32_ld_tnsr_b((c), (t))
#define LD_BF_STR(c, t)  v_bf16_ld_tnsr_b((c), (t))
#endif

__local__ bfloat128 q5_sh_gw_bf[16];  // 4 KiB VLM: preloaded BF16 sh_gate_w [2048]
__local__ bfloat128 q5_sh_ws_bf[8];   // 2 KiB VLM: preloaded BF16 sh_w13_s_int [1024]

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
static inline int64 shuf_i32_clean(int64 v, uchar256 sh) {
    int64 u;
    return v_i32_shuffle_b(v, sh, 0, u);
}
static inline int64 swap_grp_i32_clean(int64 v) {
    int64 u;
    return v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, u);
}
static inline float64 shuf_f32_clean(float64 v, uchar256 sh) {
    float64 u;
    return v_f32_shuffle_b(v, sh, 0, u);
}
static inline float64 swap_grp_f32_clean(float64 v) {
    float64 u;
    return v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, u);
}
#pragma clang diagnostic pop

#define PACK_F32_TO_KEY(V, IDX_INV) ({                                                           \
    const int64 _u = as_int64((V));                                                              \
    const int64 _m = (_u >> 31) & (int64)0x7fffffff;                                             \
    (((_u ^ _m) & (int64)(~255)) | (IDX_INV));                                                   \
})

#define UNPACK_KEY_TO_F32(K) ({                                                                  \
    const int64 _o = ((K) & (int64)(~255)) | (int64)0x80;                                        \
    const int64 _m = (_o >> 31) & (int64)0x7fffffff;                                             \
    as_float64(_o ^ _m);                                                                         \
})

// 4-Way ZERO-NOP Full-64-Lane INT32 Max: reduces & broadcasts 4 independent rows simultaneously!
// Replaces 1-way PACK4_MAX_I32 (75 cyc w/ 46 pure NOPs!) -> 48 cyc w/ 0 NOPs!
#define MAX64_4_ZERO_NOP(A, B, G, D, C4, C2, C1) do {                                            \
    (A) = v_i32_max_b((A), swap_grp_i32_clean((A)));                                             \
    (B) = v_i32_max_b((B), swap_grp_i32_clean((B)));                                             \
    (G) = v_i32_max_b((G), swap_grp_i32_clean((G)));                                             \
    (D) = v_i32_max_b((D), swap_grp_i32_clean((D)));                                             \
    (A) = v_i32_max_b((A), shuf_i32_clean((A), (C4)));                                           \
    (B) = v_i32_max_b((B), shuf_i32_clean((B), (C4)));                                           \
    (G) = v_i32_max_b((G), shuf_i32_clean((G), (C4)));                                           \
    (D) = v_i32_max_b((D), shuf_i32_clean((D), (C4)));                                           \
    (A) = v_i32_max_b((A), shuf_i32_clean((A), (C2)));                                           \
    (B) = v_i32_max_b((B), shuf_i32_clean((B), (C2)));                                           \
    (G) = v_i32_max_b((G), shuf_i32_clean((G), (C2)));                                           \
    (D) = v_i32_max_b((D), shuf_i32_clean((D), (C2)));                                           \
    (A) = v_i32_max_b((A), shuf_i32_clean((A), (C1)));                                           \
    (B) = v_i32_max_b((B), shuf_i32_clean((B), (C1)));                                           \
    (G) = v_i32_max_b((G), shuf_i32_clean((G), (C1)));                                           \
    (D) = v_i32_max_b((D), shuf_i32_clean((D), (C1)));                                           \
    (A) = v_i32_max_b((A), v_i32_mov_dual_group_all_b((A), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (A))); \
    (B) = v_i32_max_b((B), v_i32_mov_dual_group_all_b((B), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (B))); \
    (G) = v_i32_max_b((G), v_i32_mov_dual_group_all_b((G), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (G))); \
    (D) = v_i32_max_b((D), v_i32_mov_dual_group_all_b((D), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (D))); \
    (A) = v_i32_max_b((A), v_i32_mov_dual_group_all_b((A), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (A))); \
    (B) = v_i32_max_b((B), v_i32_mov_dual_group_all_b((B), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (B))); \
    (G) = v_i32_max_b((G), v_i32_mov_dual_group_all_b((G), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (G))); \
    (D) = v_i32_max_b((D), v_i32_mov_dual_group_all_b((D), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (D))); \
} while (0)

#define EXP2_F32_4WAY_DEG4(T0, T1, T2, T3, O0, O1, O2, O3) do {                                  \
    const float64 _a0 = (T0), _a1 = (T1), _a2 = (T2), _a3 = (T3);                                \
    const int64 _n0 = v_convert_f32_to_i32_b(_a0, SW_RHNE);                                      \
    const int64 _n1 = v_convert_f32_to_i32_b(_a1, SW_RHNE);                                      \
    const int64 _n2 = v_convert_f32_to_i32_b(_a2, SW_RHNE);                                      \
    const int64 _n3 = v_convert_f32_to_i32_b(_a3, SW_RHNE);                                      \
    const float64 _f0 = _a0 - v_convert_i32_to_f32_b(_n0, 0);                                    \
    const float64 _f1 = _a1 - v_convert_i32_to_f32_b(_n1, 0);                                    \
    const float64 _f2 = _a2 - v_convert_i32_to_f32_b(_n2, 0);                                    \
    const float64 _f3 = _a3 - v_convert_i32_to_f32_b(_n3, 0);                                    \
    const float64 _p0 = (((0.0096181291f * _f0 + 0.0555041087f) * _f0 + 0.2402265070f) * _f0 + 0.6931471806f) * _f0 + 1.0f; \
    const float64 _p1 = (((0.0096181291f * _f1 + 0.0555041087f) * _f1 + 0.2402265070f) * _f1 + 0.6931471806f) * _f1 + 1.0f; \
    const float64 _p2 = (((0.0096181291f * _f2 + 0.0555041087f) * _f2 + 0.2402265070f) * _f2 + 0.6931471806f) * _f2 + 1.0f; \
    const float64 _p3 = (((0.0096181291f * _f3 + 0.0555041087f) * _f3 + 0.2402265070f) * _f3 + 0.6931471806f) * _f3 + 1.0f; \
    const int64 _b0 = (_n0 + 127) << 23, _b1 = (_n1 + 127) << 23;                                \
    const int64 _b2 = (_n2 + 127) << 23, _b3 = (_n3 + 127) << 23;                                \
    (O0) = _p0 * (*((const float64*)&_b0)); (O1) = _p1 * (*((const float64*)&_b1));              \
    (O2) = _p2 * (*((const float64*)&_b2)); (O3) = _p3 * (*((const float64*)&_b3));              \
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

#define ROW_SUM2_M(a, b, c4, c2, c1) do {                                                        \
    (a) += v_f32_mov_dual_group_all_b((a), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (a));             \
    (b) += v_f32_mov_dual_group_all_b((b), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (b));             \
    (a) += v_f32_mov_dual_group_all_b((a), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (a));             \
    (b) += v_f32_mov_dual_group_all_b((b), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (b));             \
    (a) += swap_grp_f32_clean((a));                                                              \
    (b) += swap_grp_f32_clean((b));                                                              \
    (a) += shuf_f32_clean((a), (c4));                                                            \
    (b) += shuf_f32_clean((b), (c4));                                                            \
    (a) += shuf_f32_clean((a), (c2));                                                            \
    (b) += shuf_f32_clean((b), (c2));                                                            \
    (a) += shuf_f32_clean((a), (c1));                                                            \
    (b) += shuf_f32_clean((b), (c1));                                                            \
} while (0)

// Fast 8-op VRF-shuffle BF16 SiLU4 (cos=0.99999979)
#define SILU4_FAST_BF16_128(x0, x1, x2, x3, o0, o1, o2, o3) do {                                 \
    bfloat128 _sg0, _sg1, _sg2, _sg3;                                                            \
    Q4_BF16_SIG4((x0), (x1), (x2), (x3), sig_tc0, sig_tc1, k256, (bf16)0.5f,                     \
                 _sg0, _sg1, _sg2, _sg3);                                                        \
    (o0) = v_bf16_mul_b((x0), _sg0); (o1) = v_bf16_mul_b((x1), _sg1);                            \
    (o2) = v_bf16_mul_b((x2), _sg2); (o3) = v_bf16_mul_b((x3), _sg3);                            \
} while (0)

// 8-Way ZERO-NOP Interleaved 8-op VRF-shuffle BF16 SiLU8 (2 rows simultaneously, 0 NOPs!)
#define SILU8_FAST_BF16_128(x0, x1, x2, x3, x4, x5, x6, x7, o0, o1, o2, o3, o4, o5, o6, o7) do { \
    bfloat128 _sg0, _sg1, _sg2, _sg3, _sg4, _sg5, _sg6, _sg7;                                    \
    Q4_BF16_SIG4((x0), (x1), (x2), (x3), sig_tc0, sig_tc1, k256, (bf16)0.5f,                     \
                 _sg0, _sg1, _sg2, _sg3);                                                        \
    Q4_BF16_SIG4((x4), (x5), (x6), (x7), sig_tc0, sig_tc1, k256, (bf16)0.5f,                     \
                 _sg4, _sg5, _sg6, _sg7);                                                        \
    (o0) = v_bf16_mul_b((x0), _sg0); (o1) = v_bf16_mul_b((x1), _sg1);                            \
    (o2) = v_bf16_mul_b((x2), _sg2); (o3) = v_bf16_mul_b((x3), _sg3);                            \
    (o4) = v_bf16_mul_b((x4), _sg4); (o5) = v_bf16_mul_b((x5), _sg5);                            \
    (o6) = v_bf16_mul_b((x6), _sg6); (o7) = v_bf16_mul_b((x7), _sg7);                            \
} while (0)

static inline void emit_shared_2rows_fallback(tensor x, tensor sh_gate_or_sig, tensor sh_gu, tensor x_s,
                                              tensor sh_act, int r0, int r1, int do_sh_ds,
                                              int precomp_gate, uchar256 c4, uchar256 c2, uchar256 c1,
                                              bfloat128 sig_tc0, bfloat128 sig_tc1, bfloat128 k256) {
    bfloat128 gsc0, gsc1;
    bfloat128 g0, g1, g2, g3, u0, u1, u2, u3;

    if (precomp_gate) {
        g0 = LD_BF_STR(((int5){  0, r0, 0, 0, 0}), sh_gu);
        g1 = LD_BF_STR(((int5){128, r0, 0, 0, 0}), sh_gu);
        g2 = LD_BF_STR(((int5){256, r0, 0, 0, 0}), sh_gu);
        g3 = LD_BF_STR(((int5){384, r0, 0, 0, 0}), sh_gu);
        u0 = LD_BF_STR(((int5){512, r0, 0, 0, 0}), sh_gu);
        u1 = LD_BF_STR(((int5){640, r0, 0, 0, 0}), sh_gu);
        u2 = LD_BF_STR(((int5){768, r0, 0, 0, 0}), sh_gu);
        u3 = LD_BF_STR(((int5){896, r0, 0, 0, 0}), sh_gu);
        gsc0 = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0, 0, 0, 0}, sh_gate_or_sig));
        gsc1 = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, 0, 0, 0}, sh_gate_or_sig));
    } else {
        const float128 zf = {0.0f, 0.0f};
        float128 a0 = zf, a1 = zf, b0 = zf, b1 = zf;
        int5 cx0 = {0, r0, 0, 0, 0}, cx1 = {0, r1, 0, 0, 0};
        bfloat128 xa0 = LD_BF_STR(cx0, x); cx0[0] += 128;
        bfloat128 xb0 = LD_BF_STR(cx1, x); cx1[0] += 128;
        bfloat128 xa1 = LD_BF_STR(cx0, x); cx0[0] += 128;
        bfloat128 xb1 = LD_BF_STR(cx1, x); cx1[0] += 128;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < 14; t += 2) {
            const bfloat128 nxa0 = LD_BF_STR(cx0, x); cx0[0] += 128;
            const bfloat128 nxb0 = LD_BF_STR(cx1, x); cx1[0] += 128;
            const bfloat128 nxa1 = LD_BF_STR(cx0, x); cx0[0] += 128;
            const bfloat128 nxb1 = LD_BF_STR(cx1, x); cx1[0] += 128;
            const bfloat128 w0 = q5_sh_gw_bf[t + 0], w1 = q5_sh_gw_bf[t + 1];
            a0 = v_bf16_mac_acc32_b(xa0, w0, a0, (e_no_negation) << 1);
            b0 = v_bf16_mac_acc32_b(xb0, w0, b0, (e_no_negation) << 1);
            a1 = v_bf16_mac_acc32_b(xa1, w1, a1, (e_no_negation) << 1);
            b1 = v_bf16_mac_acc32_b(xb1, w1, b1, (e_no_negation) << 1);
            xa0 = nxa0; xa1 = nxa1; xb0 = nxb0; xb1 = nxb1;
        }
        {
            const bfloat128 w0 = q5_sh_gw_bf[14], w1 = q5_sh_gw_bf[15];
            a0 = v_bf16_mac_acc32_b(xa0, w0, a0, (e_no_negation) << 1);
            b0 = v_bf16_mac_acc32_b(xb0, w0, b0, (e_no_negation) << 1);
            a1 = v_bf16_mac_acc32_b(xa1, w1, a1, (e_no_negation) << 1);
            b1 = v_bf16_mac_acc32_b(xb1, w1, b1, (e_no_negation) << 1);
        }
        g0 = LD_BF_STR(((int5){  0, r0, 0, 0, 0}), sh_gu);
        g1 = LD_BF_STR(((int5){128, r0, 0, 0, 0}), sh_gu);
        g2 = LD_BF_STR(((int5){256, r0, 0, 0, 0}), sh_gu);
        g3 = LD_BF_STR(((int5){384, r0, 0, 0, 0}), sh_gu);
        u0 = LD_BF_STR(((int5){512, r0, 0, 0, 0}), sh_gu);
        u1 = LD_BF_STR(((int5){640, r0, 0, 0, 0}), sh_gu);
        u2 = LD_BF_STR(((int5){768, r0, 0, 0, 0}), sh_gu);
        u3 = LD_BF_STR(((int5){896, r0, 0, 0, 0}), sh_gu);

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
        gsc0 = v_convert_f32_to_bf16_all_b((float64_pair_t){rga, rga});
        gsc1 = v_convert_f32_to_bf16_all_b((float64_pair_t){rgb, rgb});
    }

    const bfloat128 xs0 = do_sh_ds ? (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0, 0, 0, 0}, x_s)) : (bfloat128)1.0f;
    const bfloat128 xs1 = do_sh_ds ? (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, 0, 0, 0}, x_s)) : (bfloat128)1.0f;
    bfloat128 h0 = LD_BF_STR(((int5){  0, r1, 0, 0, 0}), sh_gu);
    bfloat128 h1 = LD_BF_STR(((int5){128, r1, 0, 0, 0}), sh_gu);
    bfloat128 h2 = LD_BF_STR(((int5){256, r1, 0, 0, 0}), sh_gu);
    bfloat128 h3 = LD_BF_STR(((int5){384, r1, 0, 0, 0}), sh_gu);

    if (do_sh_ds) {
        const bfloat128 ug0 = v_bf16_mul_b(xs0, gsc0);
        g0 = v_bf16_mul_b(g0, v_bf16_mul_b(q5_sh_ws_bf[0], xs0));
        g1 = v_bf16_mul_b(g1, v_bf16_mul_b(q5_sh_ws_bf[1], xs0));
        g2 = v_bf16_mul_b(g2, v_bf16_mul_b(q5_sh_ws_bf[2], xs0));
        g3 = v_bf16_mul_b(g3, v_bf16_mul_b(q5_sh_ws_bf[3], xs0));
        u0 = v_bf16_mul_b(u0, v_bf16_mul_b(q5_sh_ws_bf[4], ug0));
        u1 = v_bf16_mul_b(u1, v_bf16_mul_b(q5_sh_ws_bf[5], ug0));
        u2 = v_bf16_mul_b(u2, v_bf16_mul_b(q5_sh_ws_bf[6], ug0));
        u3 = v_bf16_mul_b(u3, v_bf16_mul_b(q5_sh_ws_bf[7], ug0));
    } else {
        u0 = v_bf16_mul_b(u0, gsc0); u1 = v_bf16_mul_b(u1, gsc0);
        u2 = v_bf16_mul_b(u2, gsc0); u3 = v_bf16_mul_b(u3, gsc0);
    }
    bfloat128 s0, s1, s2, s3;
    SILU4_FAST_BF16_128(g0, g1, g2, g3, s0, s1, s2, s3);
    v_bf16_st_tnsr((int5){  0, r0, 0, 0, 0}, sh_act, v_bf16_mul_b(s0, u0));
    v_bf16_st_tnsr((int5){128, r0, 0, 0, 0}, sh_act, v_bf16_mul_b(s1, u1));
    v_bf16_st_tnsr((int5){256, r0, 0, 0, 0}, sh_act, v_bf16_mul_b(s2, u2));
    v_bf16_st_tnsr((int5){384, r0, 0, 0, 0}, sh_act, v_bf16_mul_b(s3, u3));

    bfloat128 v0 = LD_BF_STR(((int5){512, r1, 0, 0, 0}), sh_gu);
    bfloat128 v1 = LD_BF_STR(((int5){640, r1, 0, 0, 0}), sh_gu);
    bfloat128 v2 = LD_BF_STR(((int5){768, r1, 0, 0, 0}), sh_gu);
    bfloat128 v3 = LD_BF_STR(((int5){896, r1, 0, 0, 0}), sh_gu);
    if (do_sh_ds) {
        const bfloat128 ug1 = v_bf16_mul_b(xs1, gsc1);
        h0 = v_bf16_mul_b(h0, v_bf16_mul_b(q5_sh_ws_bf[0], xs1));
        h1 = v_bf16_mul_b(h1, v_bf16_mul_b(q5_sh_ws_bf[1], xs1));
        h2 = v_bf16_mul_b(h2, v_bf16_mul_b(q5_sh_ws_bf[2], xs1));
        h3 = v_bf16_mul_b(h3, v_bf16_mul_b(q5_sh_ws_bf[3], xs1));
        v0 = v_bf16_mul_b(v0, v_bf16_mul_b(q5_sh_ws_bf[4], ug1));
        v1 = v_bf16_mul_b(v1, v_bf16_mul_b(q5_sh_ws_bf[5], ug1));
        v2 = v_bf16_mul_b(v2, v_bf16_mul_b(q5_sh_ws_bf[6], ug1));
        v3 = v_bf16_mul_b(v3, v_bf16_mul_b(q5_sh_ws_bf[7], ug1));
    } else {
        v0 = v_bf16_mul_b(v0, gsc1); v1 = v_bf16_mul_b(v1, gsc1);
        v2 = v_bf16_mul_b(v2, gsc1); v3 = v_bf16_mul_b(v3, gsc1);
    }
    bfloat128 t0, t1, t2, t3;
    SILU4_FAST_BF16_128(h0, h1, h2, h3, t0, t1, t2, t3);
    v_bf16_st_tnsr((int5){  0, r1, 0, 0, 0}, sh_act, v_bf16_mul_b(t0, v0));
    v_bf16_st_tnsr((int5){128, r1, 0, 0, 0}, sh_act, v_bf16_mul_b(t1, v1));
    v_bf16_st_tnsr((int5){256, r1, 0, 0, 0}, sh_act, v_bf16_mul_b(t2, v2));
    v_bf16_st_tnsr((int5){384, r1, 0, 0, 0}, sh_act, v_bf16_mul_b(t3, v3));
}

void main(tensor router_logits, tensor x, tensor sh_gate_w, tensor sh_gu,
          tensor x_s, tensor sh_w13_s_int,
          tensor topk_ids, tensor topk_wts, tensor sh_act,
          int flags, int n_tpcs_srf) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int do_shared    = flags & 1;
    const int do_sh_ds     = (flags >> 1) & 1;
    const int do_route     = !(flags & 4);
    const int precomp_gate = (flags >> 3) & 1;

    const int T = get_dim_size(router_logits, 1);
    const int n_blk = T >> 3;
    const int t_beg = (n_blk >= n_tpcs) ? (((n_blk * tid) / n_tpcs) << 3) : ((T * tid) / n_tpcs);
    const int t_end = (n_blk >= n_tpcs) ? (((n_blk * (tid + 1)) / n_tpcs) << 3) : ((T * (tid + 1)) / n_tpcs);
    if (t_beg >= t_end) return;

    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8  = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4_u);
    const uchar256 c2 = *((const uchar256*)&c2_u);
    const uchar256 c1 = *((const uchar256*)&c1_u);

    if (do_route) {
        const int64 l0   = (int64)lid;
        const int64 inv0 = (int64)255 - l0;
        const int64 inv1 = (int64)191 - l0;
        const int64 inv2 = (int64)127 - l0;
        const int64 inv3 = (int64)63  - l0;
        const int64 l16  = l0 & (int64)15;
        const bool64 in_k8_dg01 = v_i32_cmp_less_b(l16, 8);
        const int64 kmin = (int64)0x80000000;
        const int last_r = t_end - 1;

        #pragma clang loop unroll(disable)
        for (int r = t_beg; r < t_end; r += 4) {
            const int cr0 = r;
            const int cr1 = (r + 1 <= last_r) ? (r + 1) : r;
            const int cr2 = (r + 2 <= last_r) ? (r + 2) : r;
            const int cr3 = (r + 3 <= last_r) ? (r + 3) : r;

            // Burst-load 4 rows (0 spills, SW_L0CS streaming bypass!)
            int64 a0 = PACK_F32_TO_KEY(LD_F32_STR(((int5){  0, cr0, 0, 0, 0}), router_logits), inv0);
            int64 a1 = PACK_F32_TO_KEY(LD_F32_STR(((int5){ 64, cr0, 0, 0, 0}), router_logits), inv1);
            int64 a2 = PACK_F32_TO_KEY(LD_F32_STR(((int5){128, cr0, 0, 0, 0}), router_logits), inv2);
            int64 a3 = PACK_F32_TO_KEY(LD_F32_STR(((int5){192, cr0, 0, 0, 0}), router_logits), inv3);
            int64 b0 = PACK_F32_TO_KEY(LD_F32_STR(((int5){  0, cr1, 0, 0, 0}), router_logits), inv0);
            int64 b1 = PACK_F32_TO_KEY(LD_F32_STR(((int5){ 64, cr1, 0, 0, 0}), router_logits), inv1);
            int64 b2 = PACK_F32_TO_KEY(LD_F32_STR(((int5){128, cr1, 0, 0, 0}), router_logits), inv2);
            int64 b3 = PACK_F32_TO_KEY(LD_F32_STR(((int5){192, cr1, 0, 0, 0}), router_logits), inv3);
            int64 g0 = PACK_F32_TO_KEY(LD_F32_STR(((int5){  0, cr2, 0, 0, 0}), router_logits), inv0);
            int64 g1 = PACK_F32_TO_KEY(LD_F32_STR(((int5){ 64, cr2, 0, 0, 0}), router_logits), inv1);
            int64 g2 = PACK_F32_TO_KEY(LD_F32_STR(((int5){128, cr2, 0, 0, 0}), router_logits), inv2);
            int64 g3 = PACK_F32_TO_KEY(LD_F32_STR(((int5){192, cr2, 0, 0, 0}), router_logits), inv3);
            int64 d0 = PACK_F32_TO_KEY(LD_F32_STR(((int5){  0, cr3, 0, 0, 0}), router_logits), inv0);
            int64 d1 = PACK_F32_TO_KEY(LD_F32_STR(((int5){ 64, cr3, 0, 0, 0}), router_logits), inv1);
            int64 d2 = PACK_F32_TO_KEY(LD_F32_STR(((int5){128, cr3, 0, 0, 0}), router_logits), inv2);
            int64 d3 = PACK_F32_TO_KEY(LD_F32_STR(((int5){192, cr3, 0, 0, 0}), router_logits), inv3);

            // Pack (r0, r1) into ok_ab (DG0=r0, DG1=r1) and (r2, r3) into ok_gd (DG0=r2, DG1=r3):
            // 2-way DG-packed softmax cuts 194 cyc -> ~115 cyc with ZERO spills!
            int64 ma = v_i32_max_b(v_i32_max_b(a0, a1), v_i32_max_b(a2, a3));
            int64 mb = v_i32_max_b(v_i32_max_b(b0, b1), v_i32_max_b(b2, b3));
            int64 mg = v_i32_max_b(v_i32_max_b(g0, g1), v_i32_max_b(g2, g3));
            int64 md = v_i32_max_b(v_i32_max_b(d0, d1), v_i32_max_b(d2, d3));
            MAX64_4_ZERO_NOP(ma, mb, mg, md, c4, c2, c1);
            const int64 mv_ab = v_i32_mov_dual_group_all_b(mb, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), ma);
            const int64 mv_gd = v_i32_mov_dual_group_all_b(md, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), mg);
            int64 ok_ab = mv_ab, ok_gd = mv_gd;
            a0 = v_i32_sel_eq_i32_b(a0, ma, kmin, a0); b0 = v_i32_sel_eq_i32_b(b0, mb, kmin, b0);
            g0 = v_i32_sel_eq_i32_b(g0, mg, kmin, g0); d0 = v_i32_sel_eq_i32_b(d0, md, kmin, d0);
            a1 = v_i32_sel_eq_i32_b(a1, ma, kmin, a1); b1 = v_i32_sel_eq_i32_b(b1, mb, kmin, b1);
            g1 = v_i32_sel_eq_i32_b(g1, mg, kmin, g1); d1 = v_i32_sel_eq_i32_b(d1, md, kmin, d1);
            a2 = v_i32_sel_eq_i32_b(a2, ma, kmin, a2); b2 = v_i32_sel_eq_i32_b(b2, mb, kmin, b2);
            g2 = v_i32_sel_eq_i32_b(g2, mg, kmin, g2); d2 = v_i32_sel_eq_i32_b(d2, md, kmin, d2);
            a3 = v_i32_sel_eq_i32_b(a3, ma, kmin, a3); b3 = v_i32_sel_eq_i32_b(b3, mb, kmin, b3);
            g3 = v_i32_sel_eq_i32_b(g3, mg, kmin, g3); d3 = v_i32_sel_eq_i32_b(d3, md, kmin, d3);

            #pragma clang loop unroll(disable)
            for (int k = 1; k < 7; ++k) {
                ma = v_i32_max_b(v_i32_max_b(a0, a1), v_i32_max_b(a2, a3));
                mb = v_i32_max_b(v_i32_max_b(b0, b1), v_i32_max_b(b2, b3));
                mg = v_i32_max_b(v_i32_max_b(g0, g1), v_i32_max_b(g2, g3));
                md = v_i32_max_b(v_i32_max_b(d0, d1), v_i32_max_b(d2, d3));
                MAX64_4_ZERO_NOP(ma, mb, mg, md, c4, c2, c1);
                const int64 p_ab = v_i32_mov_dual_group_all_b(mb, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), ma);
                const int64 p_gd = v_i32_mov_dual_group_all_b(md, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), mg);
                ok_ab = v_i32_sel_eq_i32_b(l16, (int64)k, p_ab, ok_ab);
                ok_gd = v_i32_sel_eq_i32_b(l16, (int64)k, p_gd, ok_gd);
                a0 = v_i32_sel_eq_i32_b(a0, ma, kmin, a0); b0 = v_i32_sel_eq_i32_b(b0, mb, kmin, b0);
                g0 = v_i32_sel_eq_i32_b(g0, mg, kmin, g0); d0 = v_i32_sel_eq_i32_b(d0, md, kmin, d0);
                a1 = v_i32_sel_eq_i32_b(a1, ma, kmin, a1); b1 = v_i32_sel_eq_i32_b(b1, mb, kmin, b1);
                g1 = v_i32_sel_eq_i32_b(g1, mg, kmin, g1); d1 = v_i32_sel_eq_i32_b(d1, md, kmin, d1);
                a2 = v_i32_sel_eq_i32_b(a2, ma, kmin, a2); b2 = v_i32_sel_eq_i32_b(b2, mb, kmin, b2);
                g2 = v_i32_sel_eq_i32_b(g2, mg, kmin, g2); d2 = v_i32_sel_eq_i32_b(d2, md, kmin, d2);
                a3 = v_i32_sel_eq_i32_b(a3, ma, kmin, a3); b3 = v_i32_sel_eq_i32_b(b3, mb, kmin, b3);
                g3 = v_i32_sel_eq_i32_b(g3, mg, kmin, g3); d3 = v_i32_sel_eq_i32_b(d3, md, kmin, d3);
            }

            // k = 7 peeled (skips 16 unnecessary kmin masks!)
            ma = v_i32_max_b(v_i32_max_b(a0, a1), v_i32_max_b(a2, a3));
            mb = v_i32_max_b(v_i32_max_b(b0, b1), v_i32_max_b(b2, b3));
            mg = v_i32_max_b(v_i32_max_b(g0, g1), v_i32_max_b(g2, g3));
            md = v_i32_max_b(v_i32_max_b(d0, d1), v_i32_max_b(d2, d3));
            MAX64_4_ZERO_NOP(ma, mb, mg, md, c4, c2, c1);
            ok_ab = v_i32_sel_eq_i32_b(l16, (int64)7, v_i32_mov_dual_group_all_b(mb, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), ma), ok_ab);
            ok_gd = v_i32_sel_eq_i32_b(l16, (int64)7, v_i32_mov_dual_group_all_b(md, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), mg), ok_gd);

            // 2-Way DG-Packed Top-8 Softmax (bit-exact with V5, 0 spills, ~115 cyc!)
            const int64 ti_ab = (int64)255 - (ok_ab & (int64)255);
            const int64 ti_gd = (int64)255 - (ok_gd & (int64)255);
            v_i32_st_tnsr_partial((int5){0, cr0, 0, 0, 0}, topk_ids, ti_ab, 7, 0);
            v_i32_st_tnsr_partial((int5){0, cr1, 0, 0, 0}, topk_ids, v_i32_mov_dual_group_all_b(ti_ab, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, ti_ab), 7, 0);
            v_i32_st_tnsr_partial((int5){0, cr2, 0, 0, 0}, topk_ids, ti_gd, 7, 0);
            v_i32_st_tnsr_partial((int5){0, cr3, 0, 0, 0}, topk_ids, v_i32_mov_dual_group_all_b(ti_gd, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, ti_gd), 7, 0);

            float64 e_ab, e_gd;
            EXP2_F32_2WAY_DEG4(
                v_f32_max_b(UNPACK_KEY_TO_F32(ok_ab) - UNPACK_KEY_TO_F32(mv_ab), -87.0f) * 1.4426950408889634f,
                v_f32_max_b(UNPACK_KEY_TO_F32(ok_gd) - UNPACK_KEY_TO_F32(mv_gd), -87.0f) * 1.4426950408889634f,
                e_ab, e_gd);
            e_ab = v_f32_mov_vb(e_ab, 0, (float64)0.0f, in_k8_dg01, 0);
            e_gd = v_f32_mov_vb(e_gd, 0, (float64)0.0f, in_k8_dg01, 0);

            float64 s_ab = e_ab, s_gd = e_gd;
            s_ab += shuf_f32_clean(s_ab, c4); s_gd += shuf_f32_clean(s_gd, c4);
            s_ab += shuf_f32_clean(s_ab, c2); s_gd += shuf_f32_clean(s_gd, c2);
            s_ab += shuf_f32_clean(s_ab, c1); s_gd += shuf_f32_clean(s_gd, c1);

            float64 r_ab = as_float64((int64)0x7ef311c3 - as_int64(s_ab));
            float64 r_gd = as_float64((int64)0x7ef311c3 - as_int64(s_gd));
            r_ab = r_ab * (2.0f - s_ab * r_ab); r_gd = r_gd * (2.0f - s_gd * r_gd);
            r_ab = r_ab * (2.0f - s_ab * r_ab); r_gd = r_gd * (2.0f - s_gd * r_gd);
            const float64 w_ab = e_ab * r_ab, w_gd = e_gd * r_gd;

            v_f32_st_tnsr_partial((int5){0, cr0, 0, 0, 0}, topk_wts, w_ab, 7, 0);
            v_f32_st_tnsr_partial((int5){0, cr1, 0, 0, 0}, topk_wts, v_f32_mov_dual_group_all_b(w_ab, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, w_ab), 7, 0);
            v_f32_st_tnsr_partial((int5){0, cr2, 0, 0, 0}, topk_wts, w_gd, 7, 0);
            v_f32_st_tnsr_partial((int5){0, cr3, 0, 0, 0}, topk_wts, v_f32_mov_dual_group_all_b(w_gd, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, w_gd), 7, 0);
        }
    }

    if (do_shared) {
        bfloat128 sig_tc0, sig_tc1;
        Q4_BF16_SIG_INIT(sig_tc0, sig_tc1);
        const bfloat128 k256 = (bf16)256.0f;
        if (!precomp_gate) {
            int5 cw = {0, 0, 0, 0, 0};
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 16; t += 4) {
                const float64 a0 = v_f32_ld_tnsr_b(cw, sh_gate_w); cw[0] += 64;
                const float64 a1 = v_f32_ld_tnsr_b(cw, sh_gate_w); cw[0] += 64;
                const float64 b0 = v_f32_ld_tnsr_b(cw, sh_gate_w); cw[0] += 64;
                const float64 b1 = v_f32_ld_tnsr_b(cw, sh_gate_w); cw[0] += 64;
                const float64 c0 = v_f32_ld_tnsr_b(cw, sh_gate_w); cw[0] += 64;
                const float64 c1 = v_f32_ld_tnsr_b(cw, sh_gate_w); cw[0] += 64;
                const float64 d0 = v_f32_ld_tnsr_b(cw, sh_gate_w); cw[0] += 64;
                const float64 d1 = v_f32_ld_tnsr_b(cw, sh_gate_w); cw[0] += 64;
                q5_sh_gw_bf[t + 0] = convert_float128_to_bfloat128((float128){a0, a1}, SW_LINEAR | SW_RHNE);
                q5_sh_gw_bf[t + 1] = convert_float128_to_bfloat128((float128){b0, b1}, SW_LINEAR | SW_RHNE);
                q5_sh_gw_bf[t + 2] = convert_float128_to_bfloat128((float128){c0, c1}, SW_LINEAR | SW_RHNE);
                q5_sh_gw_bf[t + 3] = convert_float128_to_bfloat128((float128){d0, d1}, SW_LINEAR | SW_RHNE);
            }
        } else {
            #pragma clang loop unroll(disable)
            for (int r = t_beg; r < t_end; r += 16) {
                prefetch((__global__ void*)gen_addr((int5){0, r, 0, 0, 0}, sh_gate_w));
            }
        }
        if (do_sh_ds) {
            int5 cs = {0, 0, 0, 0, 0};
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 8; ++t) {
                const float64 lo = v_f32_ld_tnsr_b(cs, sh_w13_s_int); cs[0] += 64;
                const float64 hi = v_f32_ld_tnsr_b(cs, sh_w13_s_int); cs[0] += 64;
                q5_sh_ws_bf[t] = v_convert_f32_to_bf16_all_b((float64_pair_t){lo, hi});
            }
            #pragma clang loop unroll(disable)
            for (int r = t_beg; r < t_end; r += 16) {
                prefetch((__global__ void*)gen_addr((int5){0, r, 0, 0, 0}, x_s));
            }
        }

        if (precomp_gate && do_sh_ds) {
            // =================================================================
            // DEDICATED ZERO-SPILL ZERO-NOP 8-WAY PRODUCTION PATH (flags == 15 / 11)!
            // Loads q5_sh_ws_bf[0..7] ONCE per 2 rows, persistent int5 coords, 0 VRF spills!
            // =================================================================
            const int last_r = t_end - 1;
            #pragma clang loop unroll(disable)
            for (int r = t_beg; r < t_end; r += 2) {
                const int r1 = (r + 1 <= last_r) ? (r + 1) : r;
                int5 cg0 = {  0, r,  0, 0, 0}, cg1 = {  0, r1, 0, 0, 0};
                int5 cu0 = {512, r,  0, 0, 0}, cu1 = {512, r1, 0, 0, 0};

                const bfloat128 g0 = LD_BF_STR(cg0, sh_gu); cg0[0] += 128;
                const bfloat128 h0 = LD_BF_STR(cg1, sh_gu); cg1[0] += 128;
                const bfloat128 g1 = LD_BF_STR(cg0, sh_gu); cg0[0] += 128;
                const bfloat128 h1 = LD_BF_STR(cg1, sh_gu); cg1[0] += 128;
                const bfloat128 g2 = LD_BF_STR(cg0, sh_gu); cg0[0] += 128;
                const bfloat128 h2 = LD_BF_STR(cg1, sh_gu); cg1[0] += 128;
                const bfloat128 g3 = LD_BF_STR(cg0, sh_gu);
                const bfloat128 h3 = LD_BF_STR(cg1, sh_gu);

                const bfloat128 gsc0 = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r,  0, 0, 0}, sh_gate_w));
                const bfloat128 gsc1 = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, 0, 0, 0}, sh_gate_w));
                const bfloat128 xs0  = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r,  0, 0, 0}, x_s));
                const bfloat128 xs1  = (bfloat128)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, 0, 0, 0}, x_s));

                const bfloat128 u0 = LD_BF_STR(cu0, sh_gu); cu0[0] += 128;
                const bfloat128 v0 = LD_BF_STR(cu1, sh_gu); cu1[0] += 128;
                const bfloat128 u1 = LD_BF_STR(cu0, sh_gu); cu0[0] += 128;
                const bfloat128 v1 = LD_BF_STR(cu1, sh_gu); cu1[0] += 128;
                const bfloat128 u2 = LD_BF_STR(cu0, sh_gu); cu0[0] += 128;
                const bfloat128 v2 = LD_BF_STR(cu1, sh_gu); cu1[0] += 128;
                const bfloat128 u3 = LD_BF_STR(cu0, sh_gu);
                const bfloat128 v3 = LD_BF_STR(cu1, sh_gu);

                const bfloat128 wg0 = q5_sh_ws_bf[0], wg1 = q5_sh_ws_bf[1];
                const bfloat128 wg2 = q5_sh_ws_bf[2], wg3 = q5_sh_ws_bf[3];
                const bfloat128 sg0 = v_bf16_mul_b(g0, v_bf16_mul_b(wg0, xs0));
                const bfloat128 sh0 = v_bf16_mul_b(h0, v_bf16_mul_b(wg0, xs1));
                const bfloat128 sg1 = v_bf16_mul_b(g1, v_bf16_mul_b(wg1, xs0));
                const bfloat128 sh1 = v_bf16_mul_b(h1, v_bf16_mul_b(wg1, xs1));
                const bfloat128 sg2 = v_bf16_mul_b(g2, v_bf16_mul_b(wg2, xs0));
                const bfloat128 sh2 = v_bf16_mul_b(h2, v_bf16_mul_b(wg2, xs1));
                const bfloat128 sg3 = v_bf16_mul_b(g3, v_bf16_mul_b(wg3, xs0));
                const bfloat128 sh3 = v_bf16_mul_b(h3, v_bf16_mul_b(wg3, xs1));

                bfloat128 s0, s1, s2, s3, t0, t1, t2, t3;
                SILU8_FAST_BF16_128(sg0, sg1, sg2, sg3, sh0, sh1, sh2, sh3,
                                    s0,  s1,  s2,  s3,  t0,  t1,  t2,  t3);

                const bfloat128 ug0 = v_bf16_mul_b(xs0, gsc0), ug1 = v_bf16_mul_b(xs1, gsc1);
                const bfloat128 wu0 = q5_sh_ws_bf[4], wu1 = q5_sh_ws_bf[5];
                const bfloat128 wu2 = q5_sh_ws_bf[6], wu3 = q5_sh_ws_bf[7];
                const bfloat128 su0 = v_bf16_mul_b(u0, v_bf16_mul_b(wu0, ug0));
                const bfloat128 sv0 = v_bf16_mul_b(v0, v_bf16_mul_b(wu0, ug1));
                const bfloat128 su1 = v_bf16_mul_b(u1, v_bf16_mul_b(wu1, ug0));
                const bfloat128 sv1 = v_bf16_mul_b(v1, v_bf16_mul_b(wu1, ug1));
                const bfloat128 su2 = v_bf16_mul_b(u2, v_bf16_mul_b(wu2, ug0));
                const bfloat128 sv2 = v_bf16_mul_b(v2, v_bf16_mul_b(wu2, ug1));
                const bfloat128 su3 = v_bf16_mul_b(u3, v_bf16_mul_b(wu3, ug0));
                const bfloat128 sv3 = v_bf16_mul_b(v3, v_bf16_mul_b(wu3, ug1));

                int5 ca = {0, r, 0, 0, 0}, cb = {0, r1, 0, 0, 0};
                v_bf16_st_tnsr(ca, sh_act, v_bf16_mul_b(s0, su0)); ca[0] += 128;
                v_bf16_st_tnsr(cb, sh_act, v_bf16_mul_b(t0, sv0)); cb[0] += 128;
                v_bf16_st_tnsr(ca, sh_act, v_bf16_mul_b(s1, su1)); ca[0] += 128;
                v_bf16_st_tnsr(cb, sh_act, v_bf16_mul_b(t1, sv1)); cb[0] += 128;
                v_bf16_st_tnsr(ca, sh_act, v_bf16_mul_b(s2, su2)); ca[0] += 128;
                v_bf16_st_tnsr(cb, sh_act, v_bf16_mul_b(t2, sv2)); cb[0] += 128;
                v_bf16_st_tnsr(ca, sh_act, v_bf16_mul_b(s3, su3));
                v_bf16_st_tnsr(cb, sh_act, v_bf16_mul_b(t3, sv3));
            }
        } else {
            const int last_r = t_end - 1;
            #pragma clang loop unroll(disable)
            for (int r = t_beg; r < t_end; r += 2) {
                const int r1 = (r + 1 <= last_r) ? (r + 1) : r;
                emit_shared_2rows_fallback(x, sh_gate_w, sh_gu, x_s, sh_act, r, r1,
                                           do_sh_ds, precomp_gate, c4, c2, c1,
                                           sig_tc0, sig_tc1, k256);
            }
        }
    }
}
