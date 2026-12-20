// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel: Qwen4 Layer-1 PLE Prefill (24-TPC Overlap-Halo Causal!).
//
// Splits sequence [0..T) into P time chunks aligned to multiples of 3 -> 4 HC groups x 3 dilation phases x P chunks
// (e.g. P = 2 -> 24 work items = 100% 24-TPC saturation with ZERO intermediate HBM buffers and ONE launch!).
//
// Optimized zero-branch 4-tile-unrolled VLIW pipeline (IDENTICAL FP sequence to qwen4_ple_decode.c!):
//   - Pre-converts linear F32 norm_key/norm_query/norm_conv -> VLM bfloat128 (12 KiB VLM)
//   - 3-slot ring buffer for c_hist (1 VLM store per tile instead of 3!)
//   - Fast 2-NR LUT-free FP32 rsqrt (~1e-6 rel err) & sigmoid (~2e-5 rel err)
//   - Zero-spill 4-tile BF16 conv1d + 4-way VPU-interleaved LUT-free BF16 SiLU
//   - Guarantees: prefill(T=12) + decode(T=4) == prefill(T=16) BIT-FOR-BIT!
//
// Tensors (dim 0 fastest): IDENTICAL ABI to qwen4_ple_decode.c!
//   0 x_res           BF16 [8192, T]   incoming 4-stream HC residual
//   1 ple_k           BF16 [8192, T]   PLE key projection output
//   2 ple_v           BF16 [2048, T]   PLE value projection output
//   3 conv_state_in   BF16 [8192, 9]   incoming 9-step dilated conv history (0=oldest, 8=newest)
//   4 norm_key        F32  [8192]      pre-folded (1 + w) linear F32
//   5 norm_query      F32  [8192]      pre-folded (1 + w) linear F32
//   6 norm_conv       F32  [8192]      pre-folded (1 + w) linear F32
//   7 conv_w          BF16 [8192, 4]   depthwise conv1d weights [tap 0..3]
//   8 x_out           BF16 [8192, T]   updated residual x_res + gv + conv_silu (MUST NOT alias x_res when P > 1!)
//   9 conv_state_out  BF16 [8192, 9]   updated 9-step conv history (ping-pong safe for ANY T >= 1)
// Scalar SRFs:
//   S0 float eps       (1e-6f)
//   S1 int   seq_len   (T >= 1; if <= 0, uses get_dim_size(x_res, 1))
//   S2 int   n_chunks  (P >= 1; e.g. 2 for 24 TPCs; grid dim 1 = 12 * P)
// Index space: dim 1 = item in [0 .. 12 * P) -> DirectPlan::add_tpc(..., 12 * P, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define PLE_H_TILES 16  // H = 2048 = 16 * 128

__local__ bfloat128 plep_nk_bf[PLE_H_TILES];
__local__ bfloat128 plep_nq_bf[PLE_H_TILES];
__local__ bfloat128 plep_nc_bf[PLE_H_TILES];
__local__ bfloat128 plep_c_hist[3 * PLE_H_TILES];
__local__ bfloat128 plep_k_buf[PLE_H_TILES];
__local__ bfloat128 plep_q_buf[PLE_H_TILES];
__local__ bfloat128 plep_gv_buf[PLE_H_TILES];
__local__ bfloat128 plep_cw_buf[4 * PLE_H_TILES];

static inline float64 plep_rsqrt_fast2(float64 value) {
    float64 y = as_float64((int64)0x5f375a86 - (as_int64(value) >> 1));
    const float64 nh = -(value * 0.5f);
    y = y * v_f32_mac_b(nh, y * y, (float64)1.5f);
    y = y * v_f32_mac_b(nh, y * y, (float64)1.5f);
    return y;
}

#define PLE_RSQRT2_FAST(V0, V1, O0, O1) do {                                                        \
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

static inline float64 plep_sigmoid_fast(float64 x) {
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

#define PLE_SILU4_BF16(O0, O1, O2, O3, X0, X1, X2, X3) do {                                         \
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

void main(tensor x_res, tensor ple_k, tensor ple_v, tensor conv_state_in,
          tensor norm_key, tensor norm_query, tensor norm_conv, tensor conv_w,
          tensor x_out, tensor conv_state_out,
          float eps, int seq_len, int n_chunks) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int T = (seq_len > 0) ? seq_len : get_dim_size(x_res, 1);
    const int P = (n_chunks > 1) ? n_chunks : 1;
    const int n_triples = (T + 2) / 3;
    const int H = 2048;
    const float inv_h = 0.00048828125f;
    const float inv_sqrt_h = 0.02209708691f;
    const int rem3 = T % 3;

    int loaded_g = -1;

    for (int item = start[1]; item < end[1]; ++item) {
        const int gp = (P == 1) ? item : (item / P);
        const int p  = (P == 1) ? 0    : (item - gp * P);
        const int g  = gp / 3;
        const int ph = gp - g * 3;
        const int base = g * H;

        const int t_beg = ((n_triples * p) / P) * 3;
        const int t_end_raw = ((n_triples * (p + 1)) / P) * 3;
        const int t_end = (p == P - 1 || t_end_raw > T) ? T : t_end_raw;

        if (t_beg >= t_end && p != P - 1) continue;

        if (g != loaded_g) {
#pragma nounroll
            for (int t = 0; t < PLE_H_TILES; ++t) {
                const int c = base + (t << 7);
                plep_nk_bf[t] = dm_f32_pair_to_bf16_linear(
                    v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, norm_key),
                    v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, norm_key));
                plep_nq_bf[t] = dm_f32_pair_to_bf16_linear(
                    v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, norm_query),
                    v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, norm_query));
                plep_nc_bf[t] = dm_f32_pair_to_bf16_linear(
                    v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, norm_conv),
                    v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, norm_conv));

                plep_cw_buf[0 * PLE_H_TILES + t] = v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, conv_w);
                plep_cw_buf[1 * PLE_H_TILES + t] = v_bf16_ld_tnsr_b((int5){c, 1, 0, 0, 0}, conv_w);
                plep_cw_buf[2 * PLE_H_TILES + t] = v_bf16_ld_tnsr_b((int5){c, 2, 0, 0, 0}, conv_w);
                plep_cw_buf[3 * PLE_H_TILES + t] = v_bf16_ld_tnsr_b((int5){c, 3, 0, 0, 0}, conv_w);
            }
            loaded_g = g;
        }

        if (t_beg < 9) {
            const int first_st = (t_beg == 0) ? 0 : ((t_beg == 3) ? 1 : 2);
            for (int s = first_st; s < 3; ++s) {
                const int st_slot = ph + s * 3;
                const int dst_off = s * PLE_H_TILES;
#pragma nounroll
                for (int t = 0; t < PLE_H_TILES; ++t) {
                    const int c = base + (t << 7);
                    plep_c_hist[dst_off + t] = v_bf16_ld_tnsr_b((int5){c, st_slot, 0, 0, 0}, conv_state_in);
                }
            }
        }

        int s0 = 0, s1 = 1, s2 = 2;
        const int t_first = (t_beg >= 9) ? (t_beg + ph - 9) : ph;

        for (int t_idx = t_first; t_idx < t_end; t_idx += 3) {
            float128 sq_k0 = {0}, sq_k1 = {0}, sq_q0 = {0}, sq_q1 = {0};
#pragma nounroll
            for (int t = 0; t < PLE_H_TILES; t += 4) {
                const int c0 = base + (t << 7);
                const bfloat128 k0 = v_bf16_ld_tnsr_b((int5){c0,       t_idx, 0, 0, 0}, ple_k);
                const bfloat128 k1 = v_bf16_ld_tnsr_b((int5){c0 + 128, t_idx, 0, 0, 0}, ple_k);
                const bfloat128 k2 = v_bf16_ld_tnsr_b((int5){c0 + 256, t_idx, 0, 0, 0}, ple_k);
                const bfloat128 k3 = v_bf16_ld_tnsr_b((int5){c0 + 384, t_idx, 0, 0, 0}, ple_k);
                const bfloat128 q0 = v_bf16_ld_tnsr_b((int5){c0,       t_idx, 0, 0, 0}, x_res);
                const bfloat128 q1 = v_bf16_ld_tnsr_b((int5){c0 + 128, t_idx, 0, 0, 0}, x_res);
                const bfloat128 q2 = v_bf16_ld_tnsr_b((int5){c0 + 256, t_idx, 0, 0, 0}, x_res);
                const bfloat128 q3 = v_bf16_ld_tnsr_b((int5){c0 + 384, t_idx, 0, 0, 0}, x_res);
                plep_k_buf[t] = k0; plep_k_buf[t + 1] = k1; plep_k_buf[t + 2] = k2; plep_k_buf[t + 3] = k3;
                plep_q_buf[t] = q0; plep_q_buf[t + 1] = q1; plep_q_buf[t + 2] = q2; plep_q_buf[t + 3] = q3;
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
            PLE_RSQRT2_FAST(dm_row_sum((sq_k0.v1 + sq_k1.v1) + (sq_k0.v2 + sq_k1.v2)) * inv_h + eps,
                            dm_row_sum((sq_q0.v1 + sq_q1.v1) + (sq_q0.v2 + sq_q1.v2)) * inv_h + eps, rk, rq);
            const bfloat128 rk_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){rk, rk});
            const bfloat128 rq_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){rq, rq});

            float128 dot0 = {0}, dot1 = {0};
#pragma nounroll
            for (int t = 0; t < PLE_H_TILES; t += 4) {
                const bfloat128 kn0 = (plep_k_buf[t]     * rk_bf) * plep_nk_bf[t];
                const bfloat128 kn1 = (plep_k_buf[t + 1] * rk_bf) * plep_nk_bf[t + 1];
                const bfloat128 kn2 = (plep_k_buf[t + 2] * rk_bf) * plep_nk_bf[t + 2];
                const bfloat128 kn3 = (plep_k_buf[t + 3] * rk_bf) * plep_nk_bf[t + 3];
                const bfloat128 qn0 = (plep_q_buf[t]     * rq_bf) * plep_nq_bf[t];
                const bfloat128 qn1 = (plep_q_buf[t + 1] * rq_bf) * plep_nq_bf[t + 1];
                const bfloat128 qn2 = (plep_q_buf[t + 2] * rq_bf) * plep_nq_bf[t + 2];
                const bfloat128 qn3 = (plep_q_buf[t + 3] * rq_bf) * plep_nq_bf[t + 3];
                dot0 = v_bf16_mac_acc32_b(kn0, qn0, dot0, (e_no_negation) << 1);
                dot1 = v_bf16_mac_acc32_b(kn1, qn1, dot1, (e_no_negation) << 1);
                dot0 = v_bf16_mac_acc32_b(kn2, qn2, dot0, (e_no_negation) << 1);
                dot1 = v_bf16_mac_acc32_b(kn3, qn3, dot1, (e_no_negation) << 1);
            }
            const float64 d_raw = dm_row_sum((dot0.v1 + dot1.v1) + (dot0.v2 + dot1.v2)) * inv_sqrt_h;
            const float64 d_abs = v_f32_max_b(v_f32_abs_b(d_raw), 1.0e-6f);
            const float64 d_sq  = d_abs * plep_rsqrt_fast2(d_abs);
            float64 d_sgn = v_f32_sel_geq_f32_b(d_raw, 0.0f, d_sq, -d_sq);
            d_sgn = v_f32_sel_eq_f32_b(d_raw, 0.0f, 0.0f, d_sgn);
            const float64 g_sig = plep_sigmoid_fast(d_sgn);
            const bfloat128 gs_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){g_sig, g_sig});

            float128 sq_c0 = {0}, sq_c1 = {0};
#pragma nounroll
            for (int t = 0; t < PLE_H_TILES; t += 4) {
                const int c0 = t << 7;
                const bfloat128 gv0 = gs_bf * v_bf16_ld_tnsr_b((int5){c0,       t_idx, 0, 0, 0}, ple_v);
                const bfloat128 gv1 = gs_bf * v_bf16_ld_tnsr_b((int5){c0 + 128, t_idx, 0, 0, 0}, ple_v);
                const bfloat128 gv2 = gs_bf * v_bf16_ld_tnsr_b((int5){c0 + 256, t_idx, 0, 0, 0}, ple_v);
                const bfloat128 gv3 = gs_bf * v_bf16_ld_tnsr_b((int5){c0 + 384, t_idx, 0, 0, 0}, ple_v);
                plep_gv_buf[t] = gv0; plep_gv_buf[t + 1] = gv1; plep_gv_buf[t + 2] = gv2; plep_gv_buf[t + 3] = gv3;
                sq_c0 = v_bf16_mac_acc32_b(gv0, gv0, sq_c0, (e_no_negation) << 1);
                sq_c1 = v_bf16_mac_acc32_b(gv1, gv1, sq_c1, (e_no_negation) << 1);
                sq_c0 = v_bf16_mac_acc32_b(gv2, gv2, sq_c0, (e_no_negation) << 1);
                sq_c1 = v_bf16_mac_acc32_b(gv3, gv3, sq_c1, (e_no_negation) << 1);
            }
            const float64 rc = plep_rsqrt_fast2(dm_row_sum((sq_c0.v1 + sq_c1.v1) + (sq_c0.v2 + sq_c1.v2)) * inv_h + eps);
            const bfloat128 rc_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){rc, rc});

            const int o0 = s0 * PLE_H_TILES;
            const int o1 = s1 * PLE_H_TILES;
            const int o2 = s2 * PLE_H_TILES;

            if (t_idx >= t_beg) {
#pragma nounroll
                for (int t = 0; t < PLE_H_TILES; t += 4) {
                    const int cg0 = base + (t << 7);

                    const bfloat128 gvn0 = (plep_gv_buf[t]     * rc_bf) * plep_nc_bf[t];
                    const bfloat128 gvn1 = (plep_gv_buf[t + 1] * rc_bf) * plep_nc_bf[t + 1];
                    const bfloat128 gvn2 = (plep_gv_buf[t + 2] * rc_bf) * plep_nc_bf[t + 2];
                    const bfloat128 gvn3 = (plep_gv_buf[t + 3] * rc_bf) * plep_nc_bf[t + 3];

                    bfloat128 cb0 = plep_c_hist[o0 + t]     * plep_cw_buf[0 * PLE_H_TILES + t];
                    bfloat128 cb1 = plep_c_hist[o0 + t + 1] * plep_cw_buf[0 * PLE_H_TILES + t + 1];
                    bfloat128 cb2 = plep_c_hist[o0 + t + 2] * plep_cw_buf[0 * PLE_H_TILES + t + 2];
                    bfloat128 cb3 = plep_c_hist[o0 + t + 3] * plep_cw_buf[0 * PLE_H_TILES + t + 3];

                    cb0 = v_bf16_mac_b(plep_c_hist[o1 + t],     plep_cw_buf[1 * PLE_H_TILES + t],     cb0);
                    cb1 = v_bf16_mac_b(plep_c_hist[o1 + t + 1], plep_cw_buf[1 * PLE_H_TILES + t + 1], cb1);
                    cb2 = v_bf16_mac_b(plep_c_hist[o1 + t + 2], plep_cw_buf[1 * PLE_H_TILES + t + 2], cb2);
                    cb3 = v_bf16_mac_b(plep_c_hist[o1 + t + 3], plep_cw_buf[1 * PLE_H_TILES + t + 3], cb3);

                    cb0 = v_bf16_mac_b(plep_c_hist[o2 + t],     plep_cw_buf[2 * PLE_H_TILES + t],     cb0);
                    cb1 = v_bf16_mac_b(plep_c_hist[o2 + t + 1], plep_cw_buf[2 * PLE_H_TILES + t + 1], cb1);
                    cb2 = v_bf16_mac_b(plep_c_hist[o2 + t + 2], plep_cw_buf[2 * PLE_H_TILES + t + 2], cb2);
                    cb3 = v_bf16_mac_b(plep_c_hist[o2 + t + 3], plep_cw_buf[2 * PLE_H_TILES + t + 3], cb3);

                    cb0 = v_bf16_mac_b(gvn0, plep_cw_buf[3 * PLE_H_TILES + t],     cb0);
                    cb1 = v_bf16_mac_b(gvn1, plep_cw_buf[3 * PLE_H_TILES + t + 1], cb1);
                    cb2 = v_bf16_mac_b(gvn2, plep_cw_buf[3 * PLE_H_TILES + t + 2], cb2);
                    cb3 = v_bf16_mac_b(gvn3, plep_cw_buf[3 * PLE_H_TILES + t + 3], cb3);

                    plep_c_hist[o0 + t]     = gvn0;
                    plep_c_hist[o0 + t + 1] = gvn1;
                    plep_c_hist[o0 + t + 2] = gvn2;
                    plep_c_hist[o0 + t + 3] = gvn3;

                    bfloat128 co0, co1, co2, co3;
                    PLE_SILU4_BF16(co0, co1, co2, co3, cb0, cb1, cb2, cb3);

                    v_bf16_st_tnsr((int5){cg0,       t_idx, 0, 0, 0}, x_out, plep_q_buf[t]     + (plep_gv_buf[t]     + co0));
                    v_bf16_st_tnsr((int5){cg0 + 128, t_idx, 0, 0, 0}, x_out, plep_q_buf[t + 1] + (plep_gv_buf[t + 1] + co1));
                    v_bf16_st_tnsr((int5){cg0 + 256, t_idx, 0, 0, 0}, x_out, plep_q_buf[t + 2] + (plep_gv_buf[t + 2] + co2));
                    v_bf16_st_tnsr((int5){cg0 + 384, t_idx, 0, 0, 0}, x_out, plep_q_buf[t + 3] + (plep_gv_buf[t + 3] + co3));
                }
            } else {
#pragma nounroll
                for (int t = 0; t < PLE_H_TILES; t += 4) {
                    plep_c_hist[o0 + t]     = (plep_gv_buf[t]     * rc_bf) * plep_nc_bf[t];
                    plep_c_hist[o0 + t + 1] = (plep_gv_buf[t + 1] * rc_bf) * plep_nc_bf[t + 1];
                    plep_c_hist[o0 + t + 2] = (plep_gv_buf[t + 2] * rc_bf) * plep_nc_bf[t + 2];
                    plep_c_hist[o0 + t + 3] = (plep_gv_buf[t + 3] * rc_bf) * plep_nc_bf[t + 3];
                }
            }
            const int tmp = s0; s0 = s1; s1 = s2; s2 = tmp;
        }

        if (p == P - 1) {
            const int dst_ph = (ph + 3 - rem3) % 3;
            const int o0 = s0 * PLE_H_TILES;
            const int o1 = s1 * PLE_H_TILES;
            const int o2 = s2 * PLE_H_TILES;
#pragma nounroll
            for (int t = 0; t < PLE_H_TILES; ++t) {
                const int c = base + (t << 7);
                v_bf16_st_tnsr((int5){c, dst_ph,     0, 0, 0}, conv_state_out, plep_c_hist[o0 + t]);
                v_bf16_st_tnsr((int5){c, dst_ph + 3, 0, 0, 0}, conv_state_out, plep_c_hist[o1 + t]);
                v_bf16_st_tnsr((int5){c, dst_ph + 6, 0, 0, 0}, conv_state_out, plep_c_hist[o2 + t]);
            }
        }
    }
}
