// SPDX-License-Identifier: Apache-2.0
// Standalone Qwen4-35B-A3B-FP8 MTP Broadcast-Add: x_mtp[t, c*2048+j] = bf16(f32(e_proj[t, j]) + f32(h_proj[t, c*2048+j])).
//
// Tensors (TPC dims, fastest first):
//   0  e_proj  BF16  [2048, T]
//   1  h_proj  BF16  [8192, T]
//   2  x_mtp   BF16  [8192, T]
// SRFs:
//   0  int n_tpcs  (0 => 24)
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor e_proj, tensor h_proj, tensor x_mtp, int n_tpcs_srf) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int T = get_dim_size(e_proj, 1);
    const int total_tiles = T << 4;  // T * 16 tiles of 128 cols
#pragma nounroll
    for (int item = tid; item < total_tiles; item += n_tpcs) {
        const int tok = item >> 4;
        const int c = (item & 15) << 7;
        const float64_pair_t ep = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, tok, 0, 0, 0}, e_proj));
        const float64_pair_t h0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 0,    tok, 0, 0, 0}, h_proj));
        const float64_pair_t h1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 2048, tok, 0, 0, 0}, h_proj));
        const float64_pair_t h2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 4096, tok, 0, 0, 0}, h_proj));
        const float64_pair_t h3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 6144, tok, 0, 0, 0}, h_proj));
        v_bf16_st_tnsr((int5){c + 0,    tok, 0, 0, 0}, x_mtp, v_convert_f32_to_bf16_all_b((float64_pair_t){ep.v1 + h0.v1, ep.v2 + h0.v2}));
        v_bf16_st_tnsr((int5){c + 2048, tok, 0, 0, 0}, x_mtp, v_convert_f32_to_bf16_all_b((float64_pair_t){ep.v1 + h1.v1, ep.v2 + h1.v2}));
        v_bf16_st_tnsr((int5){c + 4096, tok, 0, 0, 0}, x_mtp, v_convert_f32_to_bf16_all_b((float64_pair_t){ep.v1 + h2.v1, ep.v2 + h2.v2}));
        v_bf16_st_tnsr((int5){c + 6144, tok, 0, 0, 0}, x_mtp, v_convert_f32_to_bf16_all_b((float64_pair_t){ep.v1 + h3.v1, ep.v2 + h3.v2}));
    }
}
