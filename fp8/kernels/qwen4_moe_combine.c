// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Stage 3 Ultra-Fast 24-TPC MoE Combine (SRAM F32 y [2048, S] + sh_out BF16 -> block_out BF16)!
//
// Computes out[c, t] = bf16((has_shared ? f32(sh_out[c, t]) : 0) + sum_{k=0..7} topk_wts[k, t] * y[c, slot_rank[k, t]])
// in ONE single pass across all 24 TPCs (128-col aligned tiles = T * 16 tiles total, 2-way accumulator interleaving!).
//
// Tensors (TPC dims, fastest first):
//   0  y          F32   [2048, S]   (SRAM Stage 2 w2 output)
//   1  slot_rank  I32   [8, T]      ((k, tok) -> slot)
//   2  topk_wts   F32   [8, T]      (renormalized FP32 routing weights)
//   3  sh_out     BF16  [2048, T]   (pre-gated shared expert output)
//   4  out        BF16  [2048, T]   (final MoE output)
// SRFs:
//   0  int has_shared  (1 = add sh_out, 0 = routed-only)
//   1  int n_tpcs      (0 => 24)
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor y, tensor slot_rank, tensor topk_wts, tensor sh_out, tensor out,
          int has_shared, int n_tpcs_srf) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int T = get_dim_size(out, 1);
    const int total_tiles = T << 4;  // H=2048 -> 16 tiles of 128 cols per token

    int last_tok = -1;
    int sl[8];
    float wt[8];

#pragma nounroll
    for (int item = tid; item < total_tiles; item += n_tpcs) {
        const int tok = item >> 4;
        const int c = (item & 15) << 7;  // tile * 128
        if (tok != last_tok) {
            last_tok = tok;
            sl[0] = s_i32_ld_g((__global__ int*)gen_addr((int5){0, tok, 0, 0, 0}, slot_rank));
            sl[1] = s_i32_ld_g((__global__ int*)gen_addr((int5){1, tok, 0, 0, 0}, slot_rank));
            sl[2] = s_i32_ld_g((__global__ int*)gen_addr((int5){2, tok, 0, 0, 0}, slot_rank));
            sl[3] = s_i32_ld_g((__global__ int*)gen_addr((int5){3, tok, 0, 0, 0}, slot_rank));
            sl[4] = s_i32_ld_g((__global__ int*)gen_addr((int5){4, tok, 0, 0, 0}, slot_rank));
            sl[5] = s_i32_ld_g((__global__ int*)gen_addr((int5){5, tok, 0, 0, 0}, slot_rank));
            sl[6] = s_i32_ld_g((__global__ int*)gen_addr((int5){6, tok, 0, 0, 0}, slot_rank));
            sl[7] = s_i32_ld_g((__global__ int*)gen_addr((int5){7, tok, 0, 0, 0}, slot_rank));
            wt[0] = s_f32_ld_g((__global__ float*)gen_addr((int5){0, tok, 0, 0, 0}, topk_wts));
            wt[1] = s_f32_ld_g((__global__ float*)gen_addr((int5){1, tok, 0, 0, 0}, topk_wts));
            wt[2] = s_f32_ld_g((__global__ float*)gen_addr((int5){2, tok, 0, 0, 0}, topk_wts));
            wt[3] = s_f32_ld_g((__global__ float*)gen_addr((int5){3, tok, 0, 0, 0}, topk_wts));
            wt[4] = s_f32_ld_g((__global__ float*)gen_addr((int5){4, tok, 0, 0, 0}, topk_wts));
            wt[5] = s_f32_ld_g((__global__ float*)gen_addr((int5){5, tok, 0, 0, 0}, topk_wts));
            wt[6] = s_f32_ld_g((__global__ float*)gen_addr((int5){6, tok, 0, 0, 0}, topk_wts));
            wt[7] = s_f32_ld_g((__global__ float*)gen_addr((int5){7, tok, 0, 0, 0}, topk_wts));
        }

        float64 a0 = 0.0f, a1 = 0.0f;
        float64 b0 = 0.0f, b1 = 0.0f;
        if (has_shared) {
            const float128 sh = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, tok, 0, 0, 0}, sh_out), SW_LINEAR);
            a0 = sh.v1;
            a1 = sh.v2;
        }

        // 2-way interleaved over top_k = 8 -> hides 4-cycle FMA latency completely!
#pragma unroll 4
        for (int k = 0; k < 8; k += 2) {
            const float64 y00 = v_f32_ld_tnsr_b((int5){c,      sl[k + 0], 0, 0, 0}, y);
            const float64 y01 = v_f32_ld_tnsr_b((int5){c + 64, sl[k + 0], 0, 0, 0}, y);
            const float64 y10 = v_f32_ld_tnsr_b((int5){c,      sl[k + 1], 0, 0, 0}, y);
            const float64 y11 = v_f32_ld_tnsr_b((int5){c + 64, sl[k + 1], 0, 0, 0}, y);
            a0 = v_f32_mac_b(y00, wt[k + 0], a0);
            a1 = v_f32_mac_b(y01, wt[k + 0], a1);
            b0 = v_f32_mac_b(y10, wt[k + 1], b0);
            b1 = v_f32_mac_b(y11, wt[k + 1], b1);
        }

        v_bf16_st_tnsr((int5){c, tok, 0, 0, 0}, out, dm_f32_pair_to_bf16_linear(a0 + b0, a1 + b1));
    }
}
