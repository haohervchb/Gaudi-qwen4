// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B (BF16) C = 1..64 Batched Layer-1 PLE Dilated Causal Conv1d + SiLU + Residual Add
//   (k = 4, dilation = 3, history = 9 tokens, C = 8192, max_slots = 64, 100% LUT-free, small_vlm = 0, 2.25 KiB VLM).
//
// Processes B independent sequences (B = 1..64) advancing K tokens each (K = 1..8, R = B * K <= 128,
// slot-major row r = b * K + k). Incremental (ct, b) indexing avoids software integer division inside the loop
// and keeps conv_w[c, 0..3] hot in VRF across all B slots!
//
// Tensors (8 <= 16 TPC limit, dim 0 fastest):
//   0 in0   z_hat         BF16 [8192, R]
//   1 in1   z             BF16 [8192, R]
//   2 in2   X_in          BF16 [8192, R]
//   3 in3   conv_w        F32  [8192, 4]                   (tap 0=r-9, 1=r-6, 2=r-3, 3=r)
//   4 in4   conv_pool_in  BF16 [8192, 9, max_slots]        (unread if reset; untouched when save_snaps == 1)
//   5 in5   slot_meta     I32  [4, B]                      ([0, b]=slot_id, [1, b]=flags_b [bit 0=reset_slot])
//   6 out0  X_out         BF16 [8192, R]                   (may alias in2)
//   7 out1  conv_out      BF16 [8192, 9, max_slots]        (save_snaps == 0, may alias in4)
//                      or BF16 [8192, 9, max_K, max_slots] (save_snaps == 1, writes [:, 0..8, k, slot])
//
// Scalar SRFs (3):
//   S0 int B      (active batch size 1..64)
//   S1 int K      (tokens per slot 1..8; R = B * K)
//   S2 int flags  (bit 0: global_reset, bit 1: save_snaps)
//
// Grid: {1, B * 64, 1, 1, 1} (24 TPCs; each item processes 128 channels across k = 0..K-1 sequentially).
#pragma clang fp contract(off)

#include "direct_math.h"

// 2.25 KiB VLM (small_vlm = 0!)
__local__ bfloat128 ple64_ring[9];

// 2-way VPU-interleaved LUT-free SiLU(z) = z / (1 + exp(-z)) with 3-NR
#define PLE64_SILU2_F32(z0, z1, o0, o1) do {                                                        \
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
          int B_srf, int K_srf, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int B            = (B_srf > 0) ? B_srf : 1;
    const int K            = (K_srf > 0) ? K_srf : 1;
    const int global_reset = flags & 1;
    const int save_snaps   = (flags >> 1) & 1;
    const bfloat128 zbf    = (bfloat128)0;

    int prev_ct = -1;
    float64 w0_lo = 0.0f, w0_hi = 0.0f;
    float64 w1_lo = 0.0f, w1_hi = 0.0f;
    float64 w2_lo = 0.0f, w2_hi = 0.0f;
    float64 w3_lo = 0.0f, w3_hi = 0.0f;

    int cur_ct = (B > 1) ? (start[1] / B) : start[1];
    int cur_b  = start[1] - cur_ct * B;

    for (int item = start[1]; item < end[1]; ++item) {
        const int ct = cur_ct;
        const int b  = cur_b;
        if (++cur_b == B) { cur_b = 0; ++cur_ct; }
        const int c  = ct << 7;

        // Reuse 4 F32 tap weights in VRF across consecutive slots sharing the same channel tile ct!
        if (ct != prev_ct) {
            w0_lo = v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, in3);
            w0_hi = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, in3);
            w1_lo = v_f32_ld_tnsr_b((int5){c,      1, 0, 0, 0}, in3);
            w1_hi = v_f32_ld_tnsr_b((int5){c + 64, 1, 0, 0, 0}, in3);
            w2_lo = v_f32_ld_tnsr_b((int5){c,      2, 0, 0, 0}, in3);
            w2_hi = v_f32_ld_tnsr_b((int5){c + 64, 2, 0, 0, 0}, in3);
            w3_lo = v_f32_ld_tnsr_b((int5){c,      3, 0, 0, 0}, in3);
            w3_hi = v_f32_ld_tnsr_b((int5){c + 64, 3, 0, 0, 0}, in3);
            prev_ct = ct;
        }

        const int slot    = s_i32_ld_g((__global__ int*)gen_addr((int5){0, b, 0, 0, 0}, in5));
        const int flags_b = s_i32_ld_g((__global__ int*)gen_addr((int5){1, b, 0, 0, 0}, in5));
        const int is_rst  = global_reset | (flags_b & 1);
        const int r_base  = b * K;

        if (is_rst) {
#pragma nounroll
            for (int j = 0; j < 9; ++j) ple64_ring[j] = zbf;
        } else {
#pragma nounroll
            for (int j = 0; j < 9; ++j) {
                ple64_ring[j] = v_bf16_ld_tnsr_b((int5){c, j, slot, 0, 0}, in4);
            }
        }

        int ring = 0;
#pragma nounroll
        for (int k = 0; k < K; ++k) {
            const int r    = r_base + k;
            const int idx0 = ring;
            const int idx1 = (ring + 3 >= 9) ? (ring - 6) : (ring + 3);
            const int idx2 = (ring + 6 >= 9) ? (ring - 3) : (ring + 6);

            const bfloat128 b_cur = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in0);
            const float128 t0 = convert_bfloat128_to_float128(ple64_ring[idx0], SW_LINEAR);
            const float128 t1 = convert_bfloat128_to_float128(ple64_ring[idx1], SW_LINEAR);
            const float128 t2 = convert_bfloat128_to_float128(ple64_ring[idx2], SW_LINEAR);
            const float128 t3 = convert_bfloat128_to_float128(b_cur,            SW_LINEAR);

            float64 acc_lo = t0.v1 * w0_lo;
            float64 acc_hi = t0.v2 * w0_hi;
            acc_lo = v_f32_mac_b(t1.v1, w1_lo, acc_lo);
            acc_hi = v_f32_mac_b(t1.v2, w1_hi, acc_hi);
            acc_lo = v_f32_mac_b(t2.v1, w2_lo, acc_lo);
            acc_hi = v_f32_mac_b(t2.v2, w2_hi, acc_hi);
            acc_lo = v_f32_mac_b(t3.v1, w3_lo, acc_lo);
            acc_hi = v_f32_mac_b(t3.v2, w3_hi, acc_hi);

            float64 s_lo, s_hi;
            PLE64_SILU2_F32(acc_lo, acc_hi, s_lo, s_hi);

            const float128 zf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in1), SW_LINEAR);
            const float128 xf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in2), SW_LINEAR);
            const float64 y_lo = xf.v1 + (zf.v1 + s_lo);
            const float64 y_hi = xf.v2 + (zf.v2 + s_hi);
            v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out0, dm_f32_pair_to_bf16_linear(y_lo, y_hi));

            ple64_ring[ring] = b_cur;
            ++ring;
            if (ring == 9) ring = 0;

            if (save_snaps) {
                int pos = ring;
#pragma nounroll
                for (int j = 0; j < 9; ++j) {
                    v_bf16_st_tnsr((int5){c, j, k, slot, 0}, out1, ple64_ring[pos]);
                    ++pos;
                    if (pos == 9) pos = 0;
                }
            }
        }

        if (!save_snaps) {
            int pos = ring;
#pragma nounroll
            for (int j = 0; j < 9; ++j) {
                v_bf16_st_tnsr((int5){c, j, slot, 0, 0}, out1, ple64_ring[pos]);
                ++pos;
                if (pos == 9) pos = 0;
            }
        }
    }
}
