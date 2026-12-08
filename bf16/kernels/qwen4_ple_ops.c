// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B (BF16) Layer-1 PLE Ops (LUT-free, small_vlm = 0, 80 KiB Large-VLM).
//
// Modes (`flags & 1`):
//   - Mode 0 (ple_gate_and_norm_conv):
//       Given K_raw [8192, R] BF16, V [2048, R] BF16, X [8192, R] BF16, pre-folded w_nk, w_nq, w_nc [8192] F32:
//         K = GroupRMSNorm_2048(K_raw; w_nk), Q = GroupRMSNorm_2048(X; w_nq)
//         For each stream c in {0..3}:
//           g_c     = dot(K_c, Q_c) / sqrt(2048.0f)
//           g_tilde = sign(g_c) * sqrt(max(|g_c|, 1e-6f))
//           Z_c     = bf16(sigmoid(g_tilde) * V)
//           Z_hat_c = GroupRMSNorm_2048(Z_c; w_nc)
//       Stores Z [8192, R] BF16 AND Z_hat [8192, R] BF16.
//       Grid: dim 1 = item in [0 .. 4 * R)  (r = item >> 2, c = item & 3).
//   - Mode 1 (ple_dilated_conv_add):
//       Causal depthwise dilated Conv1d (k = 4, dilation = 3, C = 8192, history len = 9 tokens [8192, 9] BF16,
//       weights conv_w [8192, 4] F32 where tap 0=r-9, 1=r-6, 2=r-3, 3=r) on Z_hat [8192, R] BF16:
//         - Updates 9-token history cleanly for BOTH prefill (R >= 1) and decode (R = 1..8)
//         - Supports is_prefill_reset (bit 1: zero history before r = 0)
//         - Supports save_snaps (bit 2: writes history after every step r into hist_out [8192, 9, R] for spec rollback!)
//         - Writes X_out[c, r] = bf16(X_in[c, r] + Z[c, r] + silu(conv_out[c, r])) (X_out may alias X_in!).
//       Grid: dim 1 = ct in [0 .. 64)  (128 channels per tile -> 64 tiles across 24 TPCs!).
//
// Tensors (8 <= 16 TPC limit, dim 0 fastest):
//   0 in0    M0: K_raw [8192, R] BF16  | M1: Z_hat [8192, R] BF16
//   1 in1    M0: V [2048, R] BF16      | M1: Z [8192, R] BF16
//   2 in2    M0: X [8192, R] BF16      | M1: X_in [8192, R] BF16
//   3 in3    M0: w_nk [8192] F32       | M1: conv_w [8192, 4] F32
//   4 in4    M0: w_nq [8192] F32       | M1: hist_in [8192, 9] BF16 (unread if is_prefill_reset)
//   5 in5    M0: w_nc [8192] F32       | M1: dummy
//   6 out0   M0: Z [8192, R] BF16      | M1: X_out [8192, R] BF16 (may alias in2)
//   7 out1   M0: Z_hat [8192, R] BF16  | M1: hist_out [8192, 9] or [8192, 9, R] BF16 (may alias in4 if !save_snaps)
//
// Scalar SRFs (3):
//   S0 float eps    (e.g. 1e-6f)
//   S1 int   R      (sequence / batch rows, used by Mode 1; ignored if <= 0 -> get_dim_size(in0, 1))
//   S2 int   flags  (bit 0: mode [0..1]; Mode 1 bit 1: is_prefill_reset; Mode 1 bit 2: save_snaps)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_PLE_MODE_MASK
#define Q4_PLE_MODE_MASK 0x03
#endif

// 8 KiB VLM (16 + 16 bfloat128s = 8192 bytes, small_vlm = 0!)
__local__ bfloat128 ple_k_buf[16];
__local__ bfloat128 ple_q_buf[16];

// 2-way VPU-interleaved LUT-free SiLU(z) = z / (1 + exp(-z))
#define PLE_SILU2_F32(z0, z1, o0, o1) do {                                                          \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                             \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                             \
    const float64 t0_ = v_f32_mac_b(zc0_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t1_ = v_f32_mac_b(zc1_, -1.4426950408889634f, (float64)127.0f);                   \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                         \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                         \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                       \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                       \
    float64 p0_ = 0.0096181291f, p1_ = 0.0096181291f;                                               \
    p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);                  \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23;                                                   \
    const float64 d0_ = 1.0f + p0_ * as_float64(b0_);                                               \
    const float64 d1_ = 1.0f + p1_ * as_float64(b1_);                                               \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                    \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                    \
    e0_ = e0_ * v_f32_mac_b(-d0_, e0_, (float64)2.0f);                                              \
    e1_ = e1_ * v_f32_mac_b(-d1_, e1_, (float64)2.0f);                                              \
    e0_ = e0_ * v_f32_mac_b(-d0_, e0_, (float64)2.0f);                                              \
    e1_ = e1_ * v_f32_mac_b(-d1_, e1_, (float64)2.0f);                                              \
    e0_ = v_f32_mac_b(e0_, v_f32_mac_b(-d0_, e0_, (float64)1.0f), e0_);                             \
    e1_ = v_f32_mac_b(e1_, v_f32_mac_b(-d1_, e1_, (float64)1.0f), e1_);                             \
    (o0) = (z0) * e0_;                                                                              \
    (o1) = (z1) * e1_;                                                                              \
} while (0)

void main(tensor in0, tensor in1, tensor in2, tensor in3,
          tensor in4, tensor in5, tensor out0, tensor out1,
          float eps, int R_srf, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode = flags & 1;
    (void)mode; (void)eps; (void)R_srf;

#if (Q4_PLE_MODE_MASK & 0x01)
    if (mode == 0) {
        // ---- Mode 0: ple_gate_and_norm_conv ----
        const float inv_2048 = 1.0f / 2048.0f;
        const float inv_sqrt_2048 = 0.02209708691207961f;

        for (int item = start[1]; item < end[1]; ++item) {
            const int r = item >> 2;
            const int c = item & 3;
            const int col_base = c << 11;

            // Pass 1: Load K_raw_c and X_c into VLM + track max_abs for overflow-safe RMSNorm
            float64 mx_k = 0.0f, mx_q = 0.0f;
#pragma nounroll
            for (int t = 0; t < 16; ++t) {
                const int off = col_base + (t << 7);
                const bfloat128 kb = v_bf16_ld_tnsr_b((int5){off, r, 0, 0, 0}, in0);
                const bfloat128 qb = v_bf16_ld_tnsr_b((int5){off, r, 0, 0, 0}, in2);
                ple_k_buf[t] = kb;
                ple_q_buf[t] = qb;
                const float64_pair_t kf = v_convert_bf16_to_f32_all_b(kb);
                const float64_pair_t qf = v_convert_bf16_to_f32_all_b(qb);
                mx_k = v_f32_max_b(mx_k, v_f32_max_b(v_f32_abs_b(kf.v1), v_f32_abs_b(kf.v2)));
                mx_q = v_f32_max_b(mx_q, v_f32_max_b(v_f32_abs_b(qf.v1), v_f32_abs_b(qf.v2)));
            }
            const float64 mk_row = dm_row_max(mx_k);
            const float64 mq_row = dm_row_max(mx_q);
            const float64 sc_k = v_f32_mov_vb(dm_rcp(mk_row), 0, (float64)1.0f, v_f32_cmp_grt_b(mk_row, 1.0e15f), 0);
            const float64 sc_q = v_f32_mov_vb(dm_rcp(mq_row), 0, (float64)1.0f, v_f32_cmp_grt_b(mq_row, 1.0e15f), 0);

            float64 sq_k = 0.0f, sq_q = 0.0f;
#pragma nounroll
            for (int t = 0; t < 16; ++t) {
                const float64_pair_t kf = v_convert_bf16_to_f32_all_b(ple_k_buf[t]);
                const float64_pair_t qf = v_convert_bf16_to_f32_all_b(ple_q_buf[t]);
                const float64 k0 = kf.v1 * sc_k, k1 = kf.v2 * sc_k;
                const float64 q0 = qf.v1 * sc_q, q1 = qf.v2 * sc_q;
                sq_k = v_f32_mac_b(k0, k0, v_f32_mac_b(k1, k1, sq_k));
                sq_q = v_f32_mac_b(q0, q0, v_f32_mac_b(q1, q1, sq_q));
            }
            float64 rrms_k, rrms_q;
            DM_RSQRT2_FMA(dm_row_sum(sq_k) * inv_2048 + (eps * sc_k) * sc_k,
                          dm_row_sum(sq_q) * inv_2048 + (eps * sc_q) * sc_q,
                          rrms_k, rrms_q);
            rrms_k = rrms_k * sc_k;
            rrms_q = rrms_q * sc_q;

            // Pass 2: Compute dot(GroupRMSNorm(K_raw; w_nk), GroupRMSNorm(X; w_nq))
            float64 dot0 = 0.0f, dot1 = 0.0f;
#pragma nounroll
            for (int t = 0; t < 16; ++t) {
                const int off = col_base + (t << 7);
                const float128 kl = convert_bfloat128_to_float128(ple_k_buf[t], SW_LINEAR);
                const float128 ql = convert_bfloat128_to_float128(ple_q_buf[t], SW_LINEAR);
                const float64 wk0 = v_f32_ld_tnsr_b((int5){off,      0, 0, 0, 0}, in3);
                const float64 wk1 = v_f32_ld_tnsr_b((int5){off + 64, 0, 0, 0, 0}, in3);
                const float64 wq0 = v_f32_ld_tnsr_b((int5){off,      0, 0, 0, 0}, in4);
                const float64 wq1 = v_f32_ld_tnsr_b((int5){off + 64, 0, 0, 0, 0}, in4);
                const float64 kn0 = (kl.v1 * rrms_k) * wk0;
                const float64 kn1 = (kl.v2 * rrms_k) * wk1;
                const float64 qn0 = (ql.v1 * rrms_q) * wq0;
                const float64 qn1 = (ql.v2 * rrms_q) * wq1;
                dot0 = v_f32_mac_b(kn0, qn0, dot0);
                dot1 = v_f32_mac_b(kn1, qn1, dot1);
            }
            const float64 g_c = dm_row_sum(dot0 + dot1) * inv_sqrt_2048;
            const float64 ag = v_f32_max_b(v_f32_abs_b(g_c), 1.0e-6f);
            const float64 mag = ag * dm_rsqrt(ag);
            const float64 smag = as_float64(as_uint64(mag) | (as_uint64(g_c) & (uint64)0x80000000u));
            const float64 g_tilde = v_f32_sel_eq_f32_b(g_c, 0.0f, 0.0f, smag);
            const float64 gate = dm_sigmoid_f32(g_tilde);

            // Pass 3: Z_c = bf16(gate * V) -> store Z, cache in ple_k_buf, compute overflow-safe RMSNorm(Z_c; w_nc)
            float64 mx_z = 0.0f;
#pragma nounroll
            for (int t = 0; t < 16; ++t) {
                const int d = t << 7;
                const float64_pair_t vf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d, r, 0, 0, 0}, in1));
                const bfloat128 zb = v_convert_f32_to_bf16_all_b((float64_pair_t){vf.v1 * gate, vf.v2 * gate});
                v_bf16_st_tnsr((int5){col_base + d, r, 0, 0, 0}, out0, zb);
                ple_k_buf[t] = zb;
                const float64_pair_t zf = v_convert_bf16_to_f32_all_b(zb);
                mx_z = v_f32_max_b(mx_z, v_f32_max_b(v_f32_abs_b(zf.v1), v_f32_abs_b(zf.v2)));
            }
            const float64 mz_row = dm_row_max(mx_z);
            const float64 sc_z = v_f32_mov_vb(dm_rcp(mz_row), 0, (float64)1.0f, v_f32_cmp_grt_b(mz_row, 1.0e15f), 0);

            float64 sq_z = 0.0f;
#pragma nounroll
            for (int t = 0; t < 16; ++t) {
                const float64_pair_t zf = v_convert_bf16_to_f32_all_b(ple_k_buf[t]);
                const float64 z0 = zf.v1 * sc_z, z1 = zf.v2 * sc_z;
                sq_z = v_f32_mac_b(z0, z0, v_f32_mac_b(z1, z1, sq_z));
            }
            const float64 rrms_z = dm_rsqrt(dm_row_sum(sq_z) * inv_2048 + (eps * sc_z) * sc_z) * sc_z;

#pragma nounroll
            for (int t = 0; t < 16; ++t) {
                const int off = col_base + (t << 7);
                const float128 zl = convert_bfloat128_to_float128(ple_k_buf[t], SW_LINEAR);
                const float64 wc0 = v_f32_ld_tnsr_b((int5){off,      0, 0, 0, 0}, in5);
                const float64 wc1 = v_f32_ld_tnsr_b((int5){off + 64, 0, 0, 0, 0}, in5);
                v_bf16_st_tnsr((int5){off, r, 0, 0, 0}, out1,
                               dm_f32_pair_to_bf16_linear((zl.v1 * rrms_z) * wc0, (zl.v2 * rrms_z) * wc1));
            }
        }
        return;
    }
#endif

#if (Q4_PLE_MODE_MASK & 0x02)
    if (mode == 1) {
        // ---- Mode 1: ple_dilated_conv_add (k = 4, dilation = 3, history = 9 tokens, C = 8192) ----
        const int is_reset = (flags >> 1) & 1;
        const int save_snaps = (flags >> 2) & 1;
        const int R = (R_srf > 0) ? R_srf : get_dim_size(in0, 1);
        const bfloat128 zbf = (bfloat128)0;

        for (int ct = start[1]; ct < end[1]; ++ct) {
            const int c = ct << 7;
            // Load 4 F32 tap weights ONCE per 128-channel tile
            const float64 w0_lo = v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, in3);
            const float64 w0_hi = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, in3);
            const float64 w1_lo = v_f32_ld_tnsr_b((int5){c,      1, 0, 0, 0}, in3);
            const float64 w1_hi = v_f32_ld_tnsr_b((int5){c + 64, 1, 0, 0, 0}, in3);
            const float64 w2_lo = v_f32_ld_tnsr_b((int5){c,      2, 0, 0, 0}, in3);
            const float64 w2_hi = v_f32_ld_tnsr_b((int5){c + 64, 2, 0, 0, 0}, in3);
            const float64 w3_lo = v_f32_ld_tnsr_b((int5){c,      3, 0, 0, 0}, in3);
            const float64 w3_hi = v_f32_ld_tnsr_b((int5){c + 64, 3, 0, 0, 0}, in3);

            // Load 9-token history ring into VLM ple_k_buf[0..8]
            if (is_reset) {
#pragma nounroll
                for (int j = 0; j < 9; ++j) ple_k_buf[j] = zbf;
            } else {
#pragma nounroll
                for (int j = 0; j < 9; ++j) {
                    ple_k_buf[j] = v_bf16_ld_tnsr_b((int5){c, j, 0, 0, 0}, in4);
                }
            }

            int ring = 0;
#pragma nounroll
            for (int r = 0; r < R; ++r) {
                const int idx0 = ring;
                const int idx1 = (ring + 3 >= 9) ? (ring - 6) : (ring + 3);
                const int idx2 = (ring + 6 >= 9) ? (ring - 3) : (ring + 6);

                const bfloat128 b_cur = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in0);
                const float128 t0 = convert_bfloat128_to_float128(ple_k_buf[idx0], SW_LINEAR);
                const float128 t1 = convert_bfloat128_to_float128(ple_k_buf[idx1], SW_LINEAR);
                const float128 t2 = convert_bfloat128_to_float128(ple_k_buf[idx2], SW_LINEAR);
                const float128 t3 = convert_bfloat128_to_float128(b_cur,           SW_LINEAR);

                float64 acc_lo = t0.v1 * w0_lo;
                float64 acc_hi = t0.v2 * w0_hi;
                acc_lo = v_f32_mac_b(t1.v1, w1_lo, acc_lo);
                acc_hi = v_f32_mac_b(t1.v2, w1_hi, acc_hi);
                acc_lo = v_f32_mac_b(t2.v1, w2_lo, acc_lo);
                acc_hi = v_f32_mac_b(t2.v2, w2_hi, acc_hi);
                acc_lo = v_f32_mac_b(t3.v1, w3_lo, acc_lo);
                acc_hi = v_f32_mac_b(t3.v2, w3_hi, acc_hi);

                float64 s_lo, s_hi;
                PLE_SILU2_F32(acc_lo, acc_hi, s_lo, s_hi);

                const float128 zf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in1), SW_LINEAR);
                const float128 xf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in2), SW_LINEAR);
                const float64 y_lo = xf.v1 + (zf.v1 + s_lo);
                const float64 y_hi = xf.v2 + (zf.v2 + s_hi);
                v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out0, dm_f32_pair_to_bf16_linear(y_lo, y_hi));

                ple_k_buf[ring] = b_cur;
                ++ring;
                if (ring == 9) ring = 0;

                if (save_snaps) {
                    int pos = ring;
#pragma nounroll
                    for (int j = 0; j < 9; ++j) {
                        v_bf16_st_tnsr((int5){c, j, r, 0, 0}, out1, ple_k_buf[pos]);
                        ++pos;
                        if (pos == 9) pos = 0;
                    }
                }
            }

            if (!save_snaps) {
                int pos = ring;
#pragma nounroll
                for (int j = 0; j < 9; ++j) {
                    v_bf16_st_tnsr((int5){c, j, 0, 0, 0}, out1, ple_k_buf[pos]);
                    ++pos;
                    if (pos == 9) pos = 0;
                }
            }
        }
        return;
    }
#endif
}
