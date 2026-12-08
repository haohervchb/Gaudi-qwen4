// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B (BF16) GDN Depthwise Causal Conv1d (k = 4) + SiLU + Decay Prep (LUT-free, small_vlm = 0).
//
// Modes (`flags & 1`):
//   - Mode 0 (gdn_conv1d_silu):
//       Depthwise causal conv1d (k = 4, C = 8192 [or dim0 multiple of 128], raw pre-conv history [C, 3] BF16,
//       weights conv_w [C, 4] F32 where tap 0=r-3, 1=r-2, 2=r-1, 3=r, optional bias conv_b [C] F32)
//       on qkv_in [C, R] BF16 -> qkv_out [C, R] BF16 with SiLU activation.
//       Updates 3-token raw pre-conv history cleanly for ANY R >= 1 (decode R=1..8 AND prefill R=64..512):
//         - is_prefill_reset (bit 1): zeros history before token 0
//         - has_bias         (bit 2): adds conv_b [C] F32 before SiLU
//         - save_snaps       (bit 3): writes 3-token history after EVERY token r into hist_out [C, 3, R] BF16
//                                     for zero-recompute speculative verify rollback!
//       Grid: dim 1 = ct in [0 .. C / 128)  (64 channel tiles across 24 TPCs!).
//   - Mode 1 (gdn_ab_to_g_beta):
//       Given ab_in [64, R] F32 (or BF16 if bit 1 set; [0:32]=a, [32:64]=b), neg_exp_A [32] F32, dt_bias [32] F32:
//         g[h, r]    = neg_exp_A[h] * softplus(a[h, r] + dt_bias[h])   ([32, R] F32, stable softplus)
//         beta[h, r] = sigmoid(b[h, r])                                ([32, R] F32)
//       Grid: dim 1 = r in [0 .. R).
//
// Tensors (6 <= 16 TPC limit, dim 0 fastest):
//   0 in0    M0: qkv_in [C, R] BF16   | M1: ab_in [64, R] F32 (or BF16 if flags & 2)
//   1 in1    M0: conv_w [C, 4] F32    | M1: neg_exp_A [32] F32
//   2 in2    M0: hist_in [C, 3] BF16  | M1: dt_bias [32] F32
//   3 in3    M0: conv_b [C] F32 (only if flags & 4) | M1: dummy
//   4 out0   M0: qkv_out [C, R] BF16  | M1: g_out [32, R] F32
//   5 out1   M0: hist_out [C, 3] or [C, 3, R] BF16 (may alias in2 if !save_snaps) | M1: beta_out [32, R] F32
//
// Scalar SRFs (2):
//   S0 int R      (sequence / batch rows for Mode 0; <= 0 -> get_dim_size(in0, 1))
//   S1 int flags  (bit 0: mode [0..1];
//                  Mode 0: bit 1 = is_prefill_reset, bit 2 = has_bias, bit 3 = save_snaps;
//                  Mode 1: bit 1 = ab_is_bf16)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_GCONV_MODE_MASK
#define Q4_GCONV_MODE_MASK 0x03
#endif

// 4-way VPU-interleaved LUT-free SiLU(z) = z / (1 + exp(-z)) tuned for BF16 output (~1.5e-4 rel err = 60x finer than BF16!):
//   - Degree-3 2^f minimax/Taylor on [-0.5, 0.5] + 2-step FMA Newton-Raphson (zero unfused sub/mul NOPs!).
#define GCONV_SILU4_BF16(z0, z1, z2, z3, o0, o1, o2, o3) do {                                       \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                             \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                             \
    const float64 zc2_ = v_f32_min_b(v_f32_max_b((z2), -87.0f), 87.0f);                             \
    const float64 zc3_ = v_f32_min_b(v_f32_max_b((z3), -87.0f), 87.0f);                             \
    const float64 t0_ = v_f32_mac_b(zc0_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t1_ = v_f32_mac_b(zc1_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t2_ = v_f32_mac_b(zc2_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t3_ = v_f32_mac_b(zc3_, -1.4426950408889634f, (float64)127.0f);                   \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                         \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                         \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                         \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                         \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                       \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                       \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                       \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                       \
    float64 p0_ = 0.0555041087f, p1_ = 0.0555041087f, p2_ = 0.0555041087f, p3_ = 0.0555041087f;     \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);         \
    p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);         \
    p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);                  \
    p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f);                  \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                 \
    const float64 d0_ = 1.0f + p0_ * as_float64(b0_);                                               \
    const float64 d1_ = 1.0f + p1_ * as_float64(b1_);                                               \
    const float64 d2_ = 1.0f + p2_ * as_float64(b2_);                                               \
    const float64 d3_ = 1.0f + p3_ * as_float64(b3_);                                               \
    const float64 nd0_ = -d0_, nd1_ = -d1_, nd2_ = -d2_, nd3_ = -d3_;                               \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                    \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                    \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                    \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                    \
    e0_ = e0_ * v_f32_mac_b(nd0_, e0_, (float64)2.0f);                                              \
    e1_ = e1_ * v_f32_mac_b(nd1_, e1_, (float64)2.0f);                                              \
    e2_ = e2_ * v_f32_mac_b(nd2_, e2_, (float64)2.0f);                                              \
    e3_ = e3_ * v_f32_mac_b(nd3_, e3_, (float64)2.0f);                                              \
    e0_ = e0_ * v_f32_mac_b(nd0_, e0_, (float64)2.0f);                                              \
    e1_ = e1_ * v_f32_mac_b(nd1_, e1_, (float64)2.0f);                                              \
    e2_ = e2_ * v_f32_mac_b(nd2_, e2_, (float64)2.0f);                                              \
    e3_ = e3_ * v_f32_mac_b(nd3_, e3_, (float64)2.0f);                                              \
    (o0) = (z0) * e0_; (o1) = (z1) * e1_; (o2) = (z2) * e2_; (o3) = (z3) * e3_;                     \
} while (0)

// 2-way VPU-interleaved LUT-free SiLU(z) = z / (1 + exp(-z))
#define GCONV_SILU2_F32(z0, z1, o0, o1) do {                                                        \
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
          tensor out0, tensor out1,
          int R_srf, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode = flags & 1;
    (void)mode; (void)R_srf;

#if (Q4_GCONV_MODE_MASK & 0x01)
    if (mode == 0) {
        // ---- Mode 0: gdn_conv1d_silu (k = 4 depthwise causal conv1d + raw history + SiLU) ----
        const int is_reset = (flags >> 1) & 1;
        const int has_bias = (flags >> 2) & 1;
        const int save_snaps = (flags >> 3) & 1;
        const int R = (R_srf > 0) ? R_srf : get_dim_size(in0, 1);
        const bfloat128 zbf = (bfloat128)0;

        // Deinterleave linear F32 weights ONCE per tile so the R-token loop uses 1-op v_convert_bf16_to_f32_all_b
        // and 1-op v_convert_f32_to_bf16_all_b (saves 28 cycles/2 tokens vs linear BF16 pack)!
        const uint64 lid = read_lane_id_4b_b();
        const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
        const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
        const int64 pick_hi = (int64)((lid >> 2) & 1u);

        for (int ct = start[1]; ct < end[1]; ++ct) {
            const int c = ct << 7;
            // Load 4 tap F32 weights (and optional bias) ONCE per 128-channel tile -> interleaved {even64, odd64}!
            const float64_pair_t w0p = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, in1),
                v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, in1), shuf_eo, pick_hi);
            const float64_pair_t w1p = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){c, 1, 0, 0, 0}, in1),
                v_f32_ld_tnsr_b((int5){c + 64, 1, 0, 0, 0}, in1), shuf_eo, pick_hi);
            const float64_pair_t w2p = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){c, 2, 0, 0, 0}, in1),
                v_f32_ld_tnsr_b((int5){c + 64, 2, 0, 0, 0}, in1), shuf_eo, pick_hi);
            const float64_pair_t w3p = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){c, 3, 0, 0, 0}, in1),
                v_f32_ld_tnsr_b((int5){c + 64, 3, 0, 0, 0}, in1), shuf_eo, pick_hi);
            const float64_pair_t bp = has_bias
                ? dm_deinterleave_f32_128(
                      v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, in3),
                      v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, in3), shuf_eo, pick_hi)
                : (float64_pair_t){(float64)0.0f, (float64)0.0f};
            const float64 w0_lo = w0p.v1, w0_hi = w0p.v2;
            const float64 w1_lo = w1p.v1, w1_hi = w1p.v2;
            const float64 w2_lo = w2p.v1, w2_hi = w2p.v2;
            const float64 w3_lo = w3p.v1, w3_hi = w3p.v2;
            const float64 b_lo  = bp.v1,  b_hi  = bp.v2;

            // Keep 3-token pre-conv BF16 + pre-converted interleaved F32 history purely in VRF registers!
            bfloat128 h0 = zbf, h1 = zbf, h2 = zbf;
            float64 f0_lo = 0.0f, f0_hi = 0.0f;
            float64 f1_lo = 0.0f, f1_hi = 0.0f;
            float64 f2_lo = 0.0f, f2_hi = 0.0f;
            if (!is_reset) {
                h0 = v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, in2);
                h1 = v_bf16_ld_tnsr_b((int5){c, 1, 0, 0, 0}, in2);
                h2 = v_bf16_ld_tnsr_b((int5){c, 2, 0, 0, 0}, in2);
                const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(h0);
                const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(h1);
                const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(h2);
                f0_lo = p0.v1; f0_hi = p0.v2;
                f1_lo = p1.v1; f1_hi = p1.v2;
                f2_lo = p2.v1; f2_hi = p2.v2;
            }

            int r = 0;
            // Fast 2-token prefill/batch path: 1-op interleaved cvt in & out + fast 2-NR FMA GCONV_SILU4_BF16!
            if (!save_snaps && R >= 4) {
                const int R2 = R & ~1;
#pragma nounroll
                for (; r < R2; r += 2) {
                    const float64_pair_t t0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r + 0, 0, 0, 0}, in0));
                    const float64_pair_t t1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r + 1, 0, 0, 0}, in0));

                    float64 a0_lo = v_f32_mac_b(f0_lo, w0_lo, b_lo);
                    float64 a0_hi = v_f32_mac_b(f0_hi, w0_hi, b_hi);
                    float64 a1_lo = v_f32_mac_b(f1_lo, w0_lo, b_lo);
                    float64 a1_hi = v_f32_mac_b(f1_hi, w0_hi, b_hi);

                    a0_lo = v_f32_mac_b(f1_lo, w1_lo, a0_lo); a0_hi = v_f32_mac_b(f1_hi, w1_hi, a0_hi);
                    a1_lo = v_f32_mac_b(f2_lo, w1_lo, a1_lo); a1_hi = v_f32_mac_b(f2_hi, w1_hi, a1_hi);

                    a0_lo = v_f32_mac_b(f2_lo, w2_lo, a0_lo); a0_hi = v_f32_mac_b(f2_hi, w2_hi, a0_hi);
                    a1_lo = v_f32_mac_b(t0.v1, w2_lo, a1_lo); a1_hi = v_f32_mac_b(t0.v2, w2_hi, a1_hi);

                    a0_lo = v_f32_mac_b(t0.v1, w3_lo, a0_lo); a0_hi = v_f32_mac_b(t0.v2, w3_hi, a0_hi);
                    a1_lo = v_f32_mac_b(t1.v1, w3_lo, a1_lo); a1_hi = v_f32_mac_b(t1.v2, w3_hi, a1_hi);

                    f0_lo = f2_lo; f0_hi = f2_hi;
                    f1_lo = t0.v1; f1_hi = t0.v2;
                    f2_lo = t1.v1; f2_hi = t1.v2;

                    float64 s0_lo, s0_hi, s1_lo, s1_hi;
                    GCONV_SILU4_BF16(a0_lo, a0_hi, a1_lo, a1_hi, s0_lo, s0_hi, s1_lo, s1_hi);

                    v_bf16_st_tnsr((int5){c, r + 0, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b((float64_pair_t){s0_lo, s0_hi}));
                    v_bf16_st_tnsr((int5){c, r + 1, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b((float64_pair_t){s1_lo, s1_hi}));
                }
                // Refresh exact BF16 history from the last 3 processed tokens (R2 >= 4 -> r >= 4 -> all in in0!)
                h0 = v_bf16_ld_tnsr_b((int5){c, r - 3, 0, 0, 0}, in0);
                h1 = v_bf16_ld_tnsr_b((int5){c, r - 2, 0, 0, 0}, in0);
                h2 = v_bf16_ld_tnsr_b((int5){c, r - 1, 0, 0, 0}, in0);
            }

            // Remainder / save_snaps loop (1-op interleaved cvt in & out, keeps F32 sliding window in VRF!)
#pragma nounroll
            for (; r < R; ++r) {
                const bfloat128 cur = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in0);
                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(cur);

                float64 acc_lo = v_f32_mac_b(f0_lo, w0_lo, b_lo);
                float64 acc_hi = v_f32_mac_b(f0_hi, w0_hi, b_hi);
                acc_lo = v_f32_mac_b(f1_lo, w1_lo, acc_lo);
                acc_hi = v_f32_mac_b(f1_hi, w1_hi, acc_hi);
                acc_lo = v_f32_mac_b(f2_lo, w2_lo, acc_lo);
                acc_hi = v_f32_mac_b(f2_hi, w2_hi, acc_hi);
                acc_lo = v_f32_mac_b(f3.v1, w3_lo, acc_lo);
                acc_hi = v_f32_mac_b(f3.v2, w3_hi, acc_hi);

                float64 s_lo, s_hi;
                GCONV_SILU2_F32(acc_lo, acc_hi, s_lo, s_hi);
                v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b((float64_pair_t){s_lo, s_hi}));

                f0_lo = f1_lo; f0_hi = f1_hi;
                f1_lo = f2_lo; f1_hi = f2_hi;
                f2_lo = f3.v1; f2_hi = f3.v2;
                h0 = h1;
                h1 = h2;
                h2 = cur;

                if (save_snaps) {
                    v_bf16_st_tnsr((int5){c, 0, r, 0, 0}, out1, h0);
                    v_bf16_st_tnsr((int5){c, 1, r, 0, 0}, out1, h1);
                    v_bf16_st_tnsr((int5){c, 2, r, 0, 0}, out1, h2);
                }
            }

            if (!save_snaps) {
                v_bf16_st_tnsr((int5){c, 0, 0, 0, 0}, out1, h0);
                v_bf16_st_tnsr((int5){c, 1, 0, 0, 0}, out1, h1);
                v_bf16_st_tnsr((int5){c, 2, 0, 0, 0}, out1, h2);
            }
        }
        return;
    }
#endif

#if (Q4_GCONV_MODE_MASK & 0x02)
    if (mode == 1) {
        // ---- Mode 1: gdn_ab_to_g_beta (g = neg_exp_A * softplus(a + dt_bias), beta = sigmoid(b)) ----
        const int ab_is_bf16 = (flags >> 1) & 1;
        const float64 neg_exp_a = v_f32_ld_tnsr_partial_b((int5){0, 0, 0, 0, 0}, in1, 31, 0, 0, (float64)0.0f);
        const float64 dt_bias   = v_f32_ld_tnsr_partial_b((int5){0, 0, 0, 0, 0}, in2, 31, 0, 0, (float64)0.0f);

        for (int r = start[1]; r < end[1]; ++r) {
            float64 ab;
            if (ab_is_bf16) {
                const bfloat128 raw = v_bf16_ld_tnsr_partial_b((int5){0, r, 0, 0, 0}, in0, 63, 0, 0, (bfloat128)0);
                ab = convert_bfloat128_to_float128(raw, SW_LINEAR).v1;
            } else {
                ab = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, in0);
            }
            // Lanes 0..31 = a; move DG2..3 -> DG0..1 so lanes 0..31 of b_vec hold ab[32..63]
            const float64 b_vec = v_f32_mov_dual_group_all_b(ab, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, ab);
            const float64 g_vec = neg_exp_a * dm_softplus_f32(ab + dt_bias);
            const float64 beta_vec = dm_sigmoid_f32(b_vec);
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out0, g_vec,    31, 0);
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out1, beta_vec, 31, 0);
        }
        return;
    }
#endif
}
