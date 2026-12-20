// SPDX-License-Identifier: Apache-2.0
// Track 2 Decode V3 Kernel:
//   Single-Launch 24-TPC Batched Multi-Slot PLE Decode + Speculative Commit + Shadow-to-Slot Copy!
//
// Modes (SRF S2 = mode):
//   mode == 0 (Forward): `B * 12` items (`bi = item/12, g = (item%12)/3, ph = item%3`).
//     Reads `all_ple_conv[..., sid]`, runs `T_slot` tokens at `row_off = bi * T_slot`, writes `x_out`
//     and `tmp_ple_conv[..., bi]`. Bit-exact with `qwen4_ple_decode.c`!
//   mode == 1 (Copy tmp -> live): `B * 9` items (`bi = item/9, row = item%9`).
//     Burst-copies 8192 BF16 from `tmp_ple_conv[..., row, bi]` -> `all_ple_conv[..., row, sid]`.
//   mode == 2 (Commit partial replay): `B * 12` items. Reads `a = acc_counts[bi]`.
//     If `a >= T_slot`, skips (tmp_ple_conv already holds exact state from verify!);
//     else replays `a` steps from `all_ple_conv[..., sid]` -> writes `tmp_ple_conv[..., bi]`.
//
// Tensors (12 <= 16 TPC limit, dim 0 fastest):
//   0  x_res         BF16 [8192, T_total]
//   1  ple_k         BF16 [8192, T_total]
//   2  ple_v         BF16 [2048, T_total]
//   3  all_ple_conv  BF16 [8192, 9, max_slots]
//   4  norm_key      F32  [8192]
//   5  norm_query    F32  [8192]
//   6  norm_conv     F32  [8192]
//   7  conv_w        BF16 [8192, 4]
//   8  x_out         BF16 [8192, T_total]
//   9  tmp_ple_conv  BF16 [8192, 9, B]
//   10 slot_ids      I32  [16]
//   11 acc_counts    I32  [16]
//
// SRFs (3):
//   S0 float eps
//   S1 int   T_slot  (1..8)
//   S2 int   mode    (0=forward, 1=copy tmp->live, 2=commit replay)
#pragma clang fp contract(off)

#include "direct_math.h"

#define PLEB_H_TILES 16

__local__ bfloat128 pleb_nk_bf[PLEB_H_TILES];
__local__ bfloat128 pleb_nq_bf[PLEB_H_TILES];
__local__ bfloat128 pleb_nc_bf[PLEB_H_TILES];
__local__ bfloat128 pleb_c_hist[3 * PLEB_H_TILES];
__local__ bfloat128 pleb_k_buf[PLEB_H_TILES];
__local__ bfloat128 pleb_q_buf[PLEB_H_TILES];
__local__ bfloat128 pleb_gv_buf[PLEB_H_TILES];
__local__ bfloat128 pleb_cw_buf[4 * PLEB_H_TILES];

static inline float64 pleb_rsqrt_fast2(float64 value) {
    float64 y = as_float64((int64)0x5f375a86 - (as_int64(value) >> 1));
    const float64 nh = -(value * 0.5f);
    y = y * v_f32_mac_b(nh, y * y, (float64)1.5f);
    y = y * v_f32_mac_b(nh, y * y, (float64)1.5f);
    return y;
}

#define PLEB_RSQRT2_FAST(V0, V1, O0, O1) do {                                                       \
    const float64 vv0_ = (V0), vv1_ = (V1);                                                         \
    float64 y0_ = as_float64((int64)0x5f375a86 - (as_int64(vv0_) >> 1));                            \
    float64 y1_ = as_float64((int64)0x5f375a86 - (as_int64(vv1_) >> 1));                            \
    const float64 nh0_ = -(vv0_ * 0.5f), nh1_ = -(vv1_ * 0.5f);                                     \
    y0_ = y0_ * v_f32_mac_b(nh0_, y0_ * y0_, (float64)1.5f);                                        \
    y1_ = y1_ * v_f32_mac_b(nh1_, y1_ * y1_, (float64)1.5f);                                        \
    y0_ = y0_ * v_f32_mac_b(nh0_, y0_ * y0_, (float64)1.5f);                                        \
    y1_ = y1_ * v_f32_mac_b(nh1_, y1_ * y1_, (float64)1.5f);                                        \
    (O0) = y0_; (O1) = y1_;                                                                         \
} while (0)

static inline float64 pleb_sigmoid_fast(float64 x) {
    const float64 xc = v_f32_min_b(v_f32_max_b(x, -80.0f), 80.0f);
    const float64 t = v_f32_mac_b(xc, -1.4426950408889634f, (float64)127.0f);
    const int64 n = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0555041087f;
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const int64 bits = n << 23;
    const float64 d = 1.0f + p * (*((const float64*)&bits));
    return dm_rcp_2nr(d);
}

#define PLEB_SILU4_BF16(O0, O1, O2, O3, X0, X1, X2, X3) do {                                        \
    const bfloat128 _x0 = (X0), _x1 = (X1), _x2 = (X2), _x3 = (X3);                                 \
    const bfloat128 _xc0 = v_bf16_min_b(v_bf16_max_b(_x0, (bf16)(-72.0f)), (bf16)72.0f);             \
    const bfloat128 _xc1 = v_bf16_min_b(v_bf16_max_b(_x1, (bf16)(-72.0f)), (bf16)72.0f);             \
    const bfloat128 _xc2 = v_bf16_min_b(v_bf16_max_b(_x2, (bf16)(-72.0f)), (bf16)72.0f);             \
    const bfloat128 _xc3 = v_bf16_min_b(v_bf16_max_b(_x3, (bf16)(-72.0f)), (bf16)72.0f);             \
    const bfloat128 _t0 = _xc0 * (bf16)(-1.44269504f);                                              \
    const bfloat128 _t1 = _xc1 * (bf16)(-1.44269504f);                                              \
    const bfloat128 _t2 = _xc2 * (bf16)(-1.44269504f);                                              \
    const bfloat128 _t3 = _xc3 * (bf16)(-1.44269504f);                                              \
    const short128 _n0 = v_convert_bf16_to_i16_b(_t0, SW_RHNE);                                     \
    const short128 _n1 = v_convert_bf16_to_i16_b(_t1, SW_RHNE);                                     \
    const short128 _n2 = v_convert_bf16_to_i16_b(_t2, SW_RHNE);                                     \
    const short128 _n3 = v_convert_bf16_to_i16_b(_t3, SW_RHNE);                                     \
    const bfloat128 _f0 = _t0 - v_convert_i16_to_bf16_b(_n0, 0);                                    \
    const bfloat128 _f1 = _t1 - v_convert_i16_to_bf16_b(_n1, 0);                                    \
    const bfloat128 _f2 = _t2 - v_convert_i16_to_bf16_b(_n2, 0);                                    \
    const bfloat128 _f3 = _t3 - v_convert_i16_to_bf16_b(_n3, 0);                                    \
    bfloat128 _p0 = v_bf16_mac_b((bfloat128)(bf16)0.2402265f, _f0, (bfloat128)(bf16)0.6931472f);    \
    bfloat128 _p1 = v_bf16_mac_b((bfloat128)(bf16)0.2402265f, _f1, (bfloat128)(bf16)0.6931472f);    \
    bfloat128 _p2 = v_bf16_mac_b((bfloat128)(bf16)0.2402265f, _f2, (bfloat128)(bf16)0.6931472f);    \
    bfloat128 _p3 = v_bf16_mac_b((bfloat128)(bf16)0.2402265f, _f3, (bfloat128)(bf16)0.6931472f);    \
    _p0 = v_bf16_mac_b(_p0, _f0, (bfloat128)(bf16)1.0f);                                            \
    _p1 = v_bf16_mac_b(_p1, _f1, (bfloat128)(bf16)1.0f);                                            \
    _p2 = v_bf16_mac_b(_p2, _f2, (bfloat128)(bf16)1.0f);                                            \
    _p3 = v_bf16_mac_b(_p3, _f3, (bfloat128)(bf16)1.0f);                                            \
    const short128 _b0 = (_n0 + (short128)127) << 7;                                                \
    const short128 _b1 = (_n1 + (short128)127) << 7;                                                \
    const short128 _b2 = (_n2 + (short128)127) << 7;                                                \
    const short128 _b3 = (_n3 + (short128)127) << 7;                                                \
    const bfloat128 _d0 = v_bf16_mac_b(_p0, *((const bfloat128*)&_b0), (bfloat128)(bf16)1.0f);      \
    const bfloat128 _d1 = v_bf16_mac_b(_p1, *((const bfloat128*)&_b1), (bfloat128)(bf16)1.0f);      \
    const bfloat128 _d2 = v_bf16_mac_b(_p2, *((const bfloat128*)&_b2), (bfloat128)(bf16)1.0f);      \
    const bfloat128 _d3 = v_bf16_mac_b(_p3, *((const bfloat128*)&_b3), (bfloat128)(bf16)1.0f);      \
    const short128 _ri0 = (short128)0x7ef3 - *((const short128*)&_d0);                              \
    const short128 _ri1 = (short128)0x7ef3 - *((const short128*)&_d1);                              \
    const short128 _ri2 = (short128)0x7ef3 - *((const short128*)&_d2);                              \
    const short128 _ri3 = (short128)0x7ef3 - *((const short128*)&_d3);                              \
    bfloat128 _r0 = *((const bfloat128*)&_ri0), _r1 = *((const bfloat128*)&_ri1);                   \
    bfloat128 _r2 = *((const bfloat128*)&_ri2), _r3 = *((const bfloat128*)&_ri3);                   \
    _r0 = _r0 * ((bfloat128)(bf16)2.0f - _d0 * _r0);                                                \
    _r1 = _r1 * ((bfloat128)(bf16)2.0f - _d1 * _r1);                                                \
    _r2 = _r2 * ((bfloat128)(bf16)2.0f - _d2 * _r2);                                                \
    _r3 = _r3 * ((bfloat128)(bf16)2.0f - _d3 * _r3);                                                \
    _r0 = _r0 * ((bfloat128)(bf16)2.0f - _d0 * _r0);                                                \
    _r1 = _r1 * ((bfloat128)(bf16)2.0f - _d1 * _r1);                                                \
    _r2 = _r2 * ((bfloat128)(bf16)2.0f - _d2 * _r2);                                                \
    _r3 = _r3 * ((bfloat128)(bf16)2.0f - _d3 * _r3);                                                \
    (O0) = _x0 * _r0; (O1) = _x1 * _r1; (O2) = _x2 * _r2; (O3) = _x3 * _r3;                         \
} while (0)

void main(tensor x_res, tensor ple_k, tensor ple_v, tensor all_ple_conv,
          tensor norm_key, tensor norm_query, tensor norm_conv, tensor conv_w,
          tensor x_out, tensor tmp_ple_conv, tensor slot_ids, tensor acc_counts,
          float eps, int T_slot, int mode) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    // Mode 1: Fast 24-TPC burst copy tmp_ple_conv[bi] -> all_ple_conv[sid] (B * 9 items)
    if (mode == 1) {
        #pragma clang loop unroll(disable)
        for (int item = start[1]; item < end[1]; ++item) {
            const int bi  = item / 9;
            const int row = item - bi * 9;
            const int sid = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, slot_ids));
            #pragma clang loop unroll(disable)
            for (int c = 0; c < 8192; c += 512) {
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c + 0,   row, bi, 0, 0}, tmp_ple_conv);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c + 128, row, bi, 0, 0}, tmp_ple_conv);
                const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){c + 256, row, bi, 0, 0}, tmp_ple_conv);
                const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){c + 384, row, bi, 0, 0}, tmp_ple_conv);
                v_bf16_st_tnsr((int5){c + 0,   row, sid, 0, 0}, all_ple_conv, b0);
                v_bf16_st_tnsr((int5){c + 128, row, sid, 0, 0}, all_ple_conv, b1);
                v_bf16_st_tnsr((int5){c + 256, row, sid, 0, 0}, all_ple_conv, b2);
                v_bf16_st_tnsr((int5){c + 384, row, sid, 0, 0}, all_ple_conv, b3);
            }
        }
        return;
    }

    const int H = 2048;
    const float inv_h = 0.00048828125f;
    const float inv_sqrt_h = 0.02209708691f;
    const int is_commit = (mode == 2);
    int loaded_g = -1;

    #pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int bi  = item / 12;
        const int rem = item - bi * 12;
        const int g   = rem / 3;
        const int ph  = rem - g * 3;
        const int base = g * H;
        const int sid = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, slot_ids));
        int T = T_slot;
        if (is_commit) {
            T = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, acc_counts));
            if (T >= T_slot) continue;  // Full accept: tmp_ple_conv[bi] already exact!
        }
        const int row_off = bi * T_slot;
        const int rem3 = T % 3;

        if (g != loaded_g) {
            #pragma nounroll
            for (int t = 0; t < PLEB_H_TILES; ++t) {
                const int c = base + (t << 7);
                pleb_nk_bf[t] = dm_f32_pair_to_bf16_linear(
                    v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, norm_key),
                    v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, norm_key));
                pleb_nq_bf[t] = dm_f32_pair_to_bf16_linear(
                    v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, norm_query),
                    v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, norm_query));
                pleb_nc_bf[t] = dm_f32_pair_to_bf16_linear(
                    v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, norm_conv),
                    v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, norm_conv));

                pleb_cw_buf[0 * PLEB_H_TILES + t] = v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, conv_w);
                pleb_cw_buf[1 * PLEB_H_TILES + t] = v_bf16_ld_tnsr_b((int5){c, 1, 0, 0, 0}, conv_w);
                pleb_cw_buf[2 * PLEB_H_TILES + t] = v_bf16_ld_tnsr_b((int5){c, 2, 0, 0, 0}, conv_w);
                pleb_cw_buf[3 * PLEB_H_TILES + t] = v_bf16_ld_tnsr_b((int5){c, 3, 0, 0, 0}, conv_w);
            }
            loaded_g = g;
        }

        #pragma nounroll
        for (int t = 0; t < PLEB_H_TILES; ++t) {
            const int c = base + (t << 7);
            pleb_c_hist[0 * PLEB_H_TILES + t] = v_bf16_ld_tnsr_b((int5){c, ph,     sid, 0, 0}, all_ple_conv);
            pleb_c_hist[1 * PLEB_H_TILES + t] = v_bf16_ld_tnsr_b((int5){c, ph + 3, sid, 0, 0}, all_ple_conv);
            pleb_c_hist[2 * PLEB_H_TILES + t] = v_bf16_ld_tnsr_b((int5){c, ph + 6, sid, 0, 0}, all_ple_conv);
        }

        int s0 = 0, s1 = 1, s2 = 2;

        #pragma clang loop unroll(disable)
        for (int t_idx = ph; t_idx < T; t_idx += 3) {
            const int rt = row_off + t_idx;
            float128 sq_k0 = {0}, sq_k1 = {0}, sq_q0 = {0}, sq_q1 = {0};
            #pragma nounroll
            for (int t = 0; t < PLEB_H_TILES; t += 4) {
                const int c0 = base + (t << 7);
                const bfloat128 k0 = v_bf16_ld_tnsr_b((int5){c0,       rt, 0, 0, 0}, ple_k);
                const bfloat128 k1 = v_bf16_ld_tnsr_b((int5){c0 + 128, rt, 0, 0, 0}, ple_k);
                const bfloat128 k2 = v_bf16_ld_tnsr_b((int5){c0 + 256, rt, 0, 0, 0}, ple_k);
                const bfloat128 k3 = v_bf16_ld_tnsr_b((int5){c0 + 384, rt, 0, 0, 0}, ple_k);
                const bfloat128 q0 = v_bf16_ld_tnsr_b((int5){c0,       rt, 0, 0, 0}, x_res);
                const bfloat128 q1 = v_bf16_ld_tnsr_b((int5){c0 + 128, rt, 0, 0, 0}, x_res);
                const bfloat128 q2 = v_bf16_ld_tnsr_b((int5){c0 + 256, rt, 0, 0, 0}, x_res);
                const bfloat128 q3 = v_bf16_ld_tnsr_b((int5){c0 + 384, rt, 0, 0, 0}, x_res);
                pleb_k_buf[t] = k0; pleb_k_buf[t + 1] = k1; pleb_k_buf[t + 2] = k2; pleb_k_buf[t + 3] = k3;
                pleb_q_buf[t] = q0; pleb_q_buf[t + 1] = q1; pleb_q_buf[t + 2] = q2; pleb_q_buf[t + 3] = q3;
                sq_k0 = v_bf16_mac_acc32_b(k0, k0, sq_k0, (e_no_negation) << 1);
                sq_k1 = v_bf16_mac_acc32_b(k1, k1, sq_k1, (e_no_negation) << 1);
                sq_q0 = v_bf16_mac_acc32_b(q0, q0, sq_q0, (e_no_negation) << 1);
                sq_q1 = v_bf16_mac_acc32_b(q1, q1, sq_q1, (e_no_negation) << 1);
                sq_k0 = v_bf16_mac_acc32_b(k2, k2, sq_k0, (e_no_negation) << 1);
                sq_k1 = v_bf16_mac_acc32_b(k3, k3, sq_k1, (e_no_negation) << 1);
                sq_q0 = v_bf16_mac_acc32_b(q2, q2, sq_q0, (e_no_negation) << 1);
                sq_q1 = v_bf16_mac_acc32_b(q3, q3, sq_q1, (e_no_negation) << 1);
            }
            float64 rk, rq;
            PLEB_RSQRT2_FAST(dm_row_sum((sq_k0.v1 + sq_k1.v1) + (sq_k0.v2 + sq_k1.v2)) * inv_h + eps,
                             dm_row_sum((sq_q0.v1 + sq_q1.v1) + (sq_q0.v2 + sq_q1.v2)) * inv_h + eps, rk, rq);
            const bfloat128 rk_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){rk, rk});
            const bfloat128 rq_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){rq, rq});

            float128 dot0 = {0}, dot1 = {0};
            #pragma nounroll
            for (int t = 0; t < PLEB_H_TILES; t += 4) {
                const bfloat128 kn0 = (pleb_k_buf[t]     * rk_bf) * pleb_nk_bf[t];
                const bfloat128 kn1 = (pleb_k_buf[t + 1] * rk_bf) * pleb_nk_bf[t + 1];
                const bfloat128 kn2 = (pleb_k_buf[t + 2] * rk_bf) * pleb_nk_bf[t + 2];
                const bfloat128 kn3 = (pleb_k_buf[t + 3] * rk_bf) * pleb_nk_bf[t + 3];
                const bfloat128 qn0 = (pleb_q_buf[t]     * rq_bf) * pleb_nq_bf[t];
                const bfloat128 qn1 = (pleb_q_buf[t + 1] * rq_bf) * pleb_nq_bf[t + 1];
                const bfloat128 qn2 = (pleb_q_buf[t + 2] * rq_bf) * pleb_nq_bf[t + 2];
                const bfloat128 qn3 = (pleb_q_buf[t + 3] * rq_bf) * pleb_nq_bf[t + 3];
                dot0 = v_bf16_mac_acc32_b(kn0, qn0, dot0, (e_no_negation) << 1);
                dot1 = v_bf16_mac_acc32_b(kn1, qn1, dot1, (e_no_negation) << 1);
                dot0 = v_bf16_mac_acc32_b(kn2, qn2, dot0, (e_no_negation) << 1);
                dot1 = v_bf16_mac_acc32_b(kn3, qn3, dot1, (e_no_negation) << 1);
            }
            const float64 d_raw = dm_row_sum((dot0.v1 + dot1.v1) + (dot0.v2 + dot1.v2)) * inv_sqrt_h;
            const float64 d_abs = v_f32_max_b(v_f32_abs_b(d_raw), 1.0e-6f);
            const float64 d_sq  = d_abs * pleb_rsqrt_fast2(d_abs);
            float64 d_sgn = v_f32_sel_geq_f32_b(d_raw, 0.0f, d_sq, -d_sq);
            d_sgn = v_f32_sel_eq_f32_b(d_raw, 0.0f, 0.0f, d_sgn);
            const float64 g_sig = pleb_sigmoid_fast(d_sgn);
            const bfloat128 gs_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){g_sig, g_sig});

            float128 sq_c0 = {0}, sq_c1 = {0};
            #pragma nounroll
            for (int t = 0; t < PLEB_H_TILES; t += 4) {
                const int c0 = t << 7;
                const bfloat128 gv0 = gs_bf * v_bf16_ld_tnsr_b((int5){c0,       rt, 0, 0, 0}, ple_v);
                const bfloat128 gv1 = gs_bf * v_bf16_ld_tnsr_b((int5){c0 + 128, rt, 0, 0, 0}, ple_v);
                const bfloat128 gv2 = gs_bf * v_bf16_ld_tnsr_b((int5){c0 + 256, rt, 0, 0, 0}, ple_v);
                const bfloat128 gv3 = gs_bf * v_bf16_ld_tnsr_b((int5){c0 + 384, rt, 0, 0, 0}, ple_v);
                pleb_gv_buf[t] = gv0; pleb_gv_buf[t + 1] = gv1; pleb_gv_buf[t + 2] = gv2; pleb_gv_buf[t + 3] = gv3;
                sq_c0 = v_bf16_mac_acc32_b(gv0, gv0, sq_c0, (e_no_negation) << 1);
                sq_c1 = v_bf16_mac_acc32_b(gv1, gv1, sq_c1, (e_no_negation) << 1);
                sq_c0 = v_bf16_mac_acc32_b(gv2, gv2, sq_c0, (e_no_negation) << 1);
                sq_c1 = v_bf16_mac_acc32_b(gv3, gv3, sq_c1, (e_no_negation) << 1);
            }
            const float64 rc = pleb_rsqrt_fast2(dm_row_sum((sq_c0.v1 + sq_c1.v1) + (sq_c0.v2 + sq_c1.v2)) * inv_h + eps);
            const bfloat128 rc_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){rc, rc});

            const int o0 = s0 * PLEB_H_TILES;
            const int o1 = s1 * PLEB_H_TILES;
            const int o2 = s2 * PLEB_H_TILES;
            #pragma nounroll
            for (int t = 0; t < PLEB_H_TILES; t += 4) {
                const int cg0 = base + (t << 7);
                const bfloat128 gvn0 = (pleb_gv_buf[t]     * rc_bf) * pleb_nc_bf[t];
                const bfloat128 gvn1 = (pleb_gv_buf[t + 1] * rc_bf) * pleb_nc_bf[t + 1];
                const bfloat128 gvn2 = (pleb_gv_buf[t + 2] * rc_bf) * pleb_nc_bf[t + 2];
                const bfloat128 gvn3 = (pleb_gv_buf[t + 3] * rc_bf) * pleb_nc_bf[t + 3];

                if (!is_commit) {
                    bfloat128 cb0 = pleb_c_hist[o0 + t]     * pleb_cw_buf[0 * PLEB_H_TILES + t];
                    bfloat128 cb1 = pleb_c_hist[o0 + t + 1] * pleb_cw_buf[0 * PLEB_H_TILES + t + 1];
                    bfloat128 cb2 = pleb_c_hist[o0 + t + 2] * pleb_cw_buf[0 * PLEB_H_TILES + t + 2];
                    bfloat128 cb3 = pleb_c_hist[o0 + t + 3] * pleb_cw_buf[0 * PLEB_H_TILES + t + 3];

                    cb0 = v_bf16_mac_b(pleb_c_hist[o1 + t],     pleb_cw_buf[1 * PLEB_H_TILES + t],     cb0);
                    cb1 = v_bf16_mac_b(pleb_c_hist[o1 + t + 1], pleb_cw_buf[1 * PLEB_H_TILES + t + 1], cb1);
                    cb2 = v_bf16_mac_b(pleb_c_hist[o1 + t + 2], pleb_cw_buf[1 * PLEB_H_TILES + t + 2], cb2);
                    cb3 = v_bf16_mac_b(pleb_c_hist[o1 + t + 3], pleb_cw_buf[1 * PLEB_H_TILES + t + 3], cb3);

                    cb0 = v_bf16_mac_b(pleb_c_hist[o2 + t],     pleb_cw_buf[2 * PLEB_H_TILES + t],     cb0);
                    cb1 = v_bf16_mac_b(pleb_c_hist[o2 + t + 1], pleb_cw_buf[2 * PLEB_H_TILES + t + 1], cb1);
                    cb2 = v_bf16_mac_b(pleb_c_hist[o2 + t + 2], pleb_cw_buf[2 * PLEB_H_TILES + t + 2], cb2);
                    cb3 = v_bf16_mac_b(pleb_c_hist[o2 + t + 3], pleb_cw_buf[2 * PLEB_H_TILES + t + 3], cb3);

                    cb0 = v_bf16_mac_b(gvn0, pleb_cw_buf[3 * PLEB_H_TILES + t],     cb0);
                    cb1 = v_bf16_mac_b(gvn1, pleb_cw_buf[3 * PLEB_H_TILES + t + 1], cb1);
                    cb2 = v_bf16_mac_b(gvn2, pleb_cw_buf[3 * PLEB_H_TILES + t + 2], cb2);
                    cb3 = v_bf16_mac_b(gvn3, pleb_cw_buf[3 * PLEB_H_TILES + t + 3], cb3);

                    bfloat128 co0, co1, co2, co3;
                    PLEB_SILU4_BF16(co0, co1, co2, co3, cb0, cb1, cb2, cb3);

                    v_bf16_st_tnsr((int5){cg0,       rt, 0, 0, 0}, x_out, pleb_q_buf[t]     + (pleb_gv_buf[t]     + co0));
                    v_bf16_st_tnsr((int5){cg0 + 128, rt, 0, 0, 0}, x_out, pleb_q_buf[t + 1] + (pleb_gv_buf[t + 1] + co1));
                    v_bf16_st_tnsr((int5){cg0 + 256, rt, 0, 0, 0}, x_out, pleb_q_buf[t + 2] + (pleb_gv_buf[t + 2] + co2));
                    v_bf16_st_tnsr((int5){cg0 + 384, rt, 0, 0, 0}, x_out, pleb_q_buf[t + 3] + (pleb_gv_buf[t + 3] + co3));
                }

                pleb_c_hist[o0 + t]     = gvn0;
                pleb_c_hist[o0 + t + 1] = gvn1;
                pleb_c_hist[o0 + t + 2] = gvn2;
                pleb_c_hist[o0 + t + 3] = gvn3;
            }
            const int tmp = s0; s0 = s1; s1 = s2; s2 = tmp;
        }

        const int dst_ph = (ph + 3 - rem3) % 3;
        const int o0 = s0 * PLEB_H_TILES;
        const int o1 = s1 * PLEB_H_TILES;
        const int o2 = s2 * PLEB_H_TILES;
        #pragma nounroll
        for (int t = 0; t < PLEB_H_TILES; ++t) {
            const int c = base + (t << 7);
            v_bf16_st_tnsr((int5){c, dst_ph,     bi, 0, 0}, tmp_ple_conv, pleb_c_hist[o0 + t]);
            v_bf16_st_tnsr((int5){c, dst_ph + 3, bi, 0, 0}, tmp_ple_conv, pleb_c_hist[o1 + t]);
            v_bf16_st_tnsr((int5){c, dst_ph + 6, bi, 0, 0}, tmp_ple_conv, pleb_c_hist[o2 + t]);
        }
    }
}
