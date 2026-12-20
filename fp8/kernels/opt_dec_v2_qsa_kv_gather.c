// SPDX-License-Identifier: Apache-2.0
// Stage 2 Decode V2 Kernel (P2-T8 #2 v2):
//   24-TPC W=2048 Union KV Tile Gather (512 union blocks = 2048 tokens x 2 KV heads = 4.0 MiB HBM -> SRAM)!
//   Early-exits immediately if `tile_id * 512 >= U` (0.1 us on unused Tile 1!).
//
// Tensors (6, dim 0 fastest):
//   0 k_cache     BF16 [256, kv_cap, 2]
//   1 v_cache     BF16 [256, kv_cap, 2]
//   2 union_blks  I32  [4096]
//   3 union_meta  I32  [64]
//   4 k_sram      BF16 [256, 2048, 2]
//   5 v_sram      BF16 [256, 2048, 2]
// SRFs (1): S0 int tile_id (0 or 1)
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor k_cache, tensor v_cache, tensor union_blks, tensor union_meta,
          tensor k_sram, tensor v_sram, int tile_id) {
    const int tid = get_index_space_offset()[1];
    if (tid < 0 || tid >= 24) return;

    const int U = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, union_meta));
    const int u_base = tile_id << 9;  // tile_id * 512 blocks (= 2048 tokens!)
    if (u_base >= U) return;

    // 1024 (kh, local_blk) items across 24 TPCs; ONLY read HBM for u < U (zero SRAM for u >= U!)
    const int valid_blks = (U - u_base >= 512) ? 512 : (U - u_base);
    const bfloat128 zbf = (bfloat128)0;
#pragma clang loop unroll(disable)
    for (int item = tid; item < 1024; item += 24) {
        const int kh  = item >> 9;
        const int lb  = item & 511;
        const int dst = lb << 2;
        if (lb < valid_blks) {
            const int src = s_i32_ld_g((__global__ int*)gen_addr((int5){u_base + lb, 0, 0, 0, 0}, union_blks)) << 2;
#pragma unroll 4
            for (int j = 0; j < 4; ++j) {
                const bfloat128 k0 = v_bf16_ld_tnsr_b((int5){  0, src + j, kh, 0, 0}, k_cache);
                const bfloat128 k1 = v_bf16_ld_tnsr_b((int5){128, src + j, kh, 0, 0}, k_cache);
                const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){  0, src + j, kh, 0, 0}, v_cache);
                const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){128, src + j, kh, 0, 0}, v_cache);
                v_bf16_st_tnsr((int5){  0, dst + j, kh, 0, 0}, k_sram, k0);
                v_bf16_st_tnsr((int5){128, dst + j, kh, 0, 0}, k_sram, k1);
                v_bf16_st_tnsr((int5){  0, dst + j, kh, 0, 0}, v_sram, v0);
                v_bf16_st_tnsr((int5){128, dst + j, kh, 0, 0}, v_sram, v1);
            }
        } else {
            // Zero padded V/K slots in SRAM so 0.0 * 0.0 = 0.0 (zero HBM reads!)
#pragma unroll 4
            for (int j = 0; j < 4; ++j) {
                v_bf16_st_tnsr((int5){  0, dst + j, kh, 0, 0}, k_sram, zbf);
                v_bf16_st_tnsr((int5){128, dst + j, kh, 0, 0}, k_sram, zbf);
                v_bf16_st_tnsr((int5){  0, dst + j, kh, 0, 0}, v_sram, zbf);
                v_bf16_st_tnsr((int5){128, dst + j, kh, 0, 0}, v_sram, zbf);
            }
        }
    }
}
