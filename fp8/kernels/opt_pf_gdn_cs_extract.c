// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Ultra-Fast Exact GDN Conv1d State Extractor for Padded Prefill Chunks (`opt_pf_gdn_cs_extract.o`).
//
// Extracts the exact 3 trailing pre-conv QKV rows `[real_len - 3, real_len - 2, real_len - 1]` from
// `qkvz BF16 [12288, T_chunk]`, applies optional FP8 de-scale `x_s[t] * w_s_int[c]` identically to
// `opt_gdn_conv_prefill.c`, and stores into `conv_state_out BF16 [8192, 3]` (~4 us/layer = 0.12 ms/30L!).
//
// Tensors (4 <= 16 TPC limit, dim 0 fastest):
//   0 qkvz            BF16 [12288, T_chunk]
//   1 x_s             F32  [T_chunk]
//   2 w_s_int         F32  [12288]
//   3 conv_state_out  BF16 [8192, 3]
// Scalar SRFs (2):
//   S0 int real_len      (>= 3; exact number of valid tokens in this padded chunk)
//   S1 int apply_scale   (0 = BF16 qkvz, 1 = FP8 qkvz with x_s * w_s_int de-scale)
// Index space: dim 1 = ch_blk in [0 .. 64) (64 * 128 = 8192 channels) -> add_tpc(..., 64, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor qkvz, tensor x_s, tensor w_s_int, tensor conv_state_out,
          int real_len, int apply_scale) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1] || real_len < 3) return;

    const int t0 = real_len - 3;
    const int t1 = real_len - 2;
    const int t2 = real_len - 1;

    bfloat128 sx0 = (bfloat128)1.0f;
    bfloat128 sx1 = (bfloat128)1.0f;
    bfloat128 sx2 = (bfloat128)1.0f;
    if (apply_scale) {
        const float s0 = s_f32_ld_g((__global__ float*)gen_addr((int5){t0, 0, 0, 0, 0}, x_s));
        const float s1 = s_f32_ld_g((__global__ float*)gen_addr((int5){t1, 0, 0, 0, 0}, x_s));
        const float s2 = s_f32_ld_g((__global__ float*)gen_addr((int5){t2, 0, 0, 0, 0}, x_s));
        sx0 = (bfloat128)((bf16)s0);
        sx1 = (bfloat128)((bf16)s1);
        sx2 = (bfloat128)((bf16)s2);
    }

#pragma nounroll
    for (int blk = start[1]; blk < end[1]; ++blk) {
        const int ch = blk << 7;
        bfloat128 x0 = v_bf16_ld_tnsr_b((int5){ch, t0, 0, 0, 0}, qkvz);
        bfloat128 x1 = v_bf16_ld_tnsr_b((int5){ch, t1, 0, 0, 0}, qkvz);
        bfloat128 x2 = v_bf16_ld_tnsr_b((int5){ch, t2, 0, 0, 0}, qkvz);
        if (apply_scale) {
            const float64 ws_lo = v_f32_ld_tnsr_b((int5){ch,      0, 0, 0, 0}, w_s_int);
            const float64 ws_hi = v_f32_ld_tnsr_b((int5){ch + 64, 0, 0, 0, 0}, w_s_int);
            const bfloat128 ws_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){ws_lo, ws_hi});
            x0 = v_bf16_mul_b(v_bf16_mul_b(x0, sx0), ws_bf);
            x1 = v_bf16_mul_b(v_bf16_mul_b(x1, sx1), ws_bf);
            x2 = v_bf16_mul_b(v_bf16_mul_b(x2, sx2), ws_bf);
        }
        v_bf16_st_tnsr((int5){ch, 0, 0, 0, 0}, conv_state_out, x0);
        v_bf16_st_tnsr((int5){ch, 1, 0, 0, 0}, conv_state_out, x1);
        v_bf16_st_tnsr((int5){ch, 2, 0, 0, 0}, conv_state_out, x2);
    }
}
