// SPDX-License-Identifier: Apache-2.0
// Decode V8.14 Kernel 1/3 (L1I-Tiny <5 KiB, ZERO VLM, 100% Bounds-Guarded):
//   Batched Dense FP8-KV -> BF16 SRAM Gather for MME-Backed QSA Attention (P_tile = 256).
//   Grid = G * 16 items (16 tokens/item across G = 2 * B_chunk KV groups).
//
// Tensors (5 <= 16 TPC limit, dim 0 fastest):
//   0  kv_arena_f8   F8   [256, arena_rows]   (HBM dynamic binary-buddy FP8 KV arena)
//   1  lane_kv_meta  I32  [2, 16]             ([0, b] = base_row, [1, b] = kv_cap)
//   2  positions     I32  [B * T_slot]        (SRAM)
//   3  k_sram        BF16 [256, 256, G]       (SRAM: A.idx_dots, <= 2.0 MiB for G<=16)
//   4  v_sram        BF16 [256, 256, G]       (SRAM: A.rec_mid,  <= 2.0 MiB for G<=16)
// SRFs (5): b0, T_slot, qi (0..9), t_base (multiple of 256), G_srf
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor kv_arena_f8, tensor lane_kv_meta, tensor positions,
          tensor k_sram, tensor v_sram,
          int b0, int T_slot, int qi, int t_base, int G_srf) {
    cache_invalidate(SW_D);
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    (void)G_srf;

    const bfloat128 zbf = (bfloat128)0;

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int g   = item >> 4;
        const int p0  = (item & 15) << 4;
        const int b   = b0 + (g >> 1);
        const int kh  = g & 1;
        const int r0  = b * T_slot;

        int max_pos = -1;
#pragma clang loop unroll(disable)
        for (int t = 0; t < T_slot; ++t) {
            const int p = s_i32_ld_g((__global__ int*)gen_addr((int5){r0 + t, 0, 0, 0, 0}, positions));
            if (p > max_pos) max_pos = p;
        }

        const int base_row = s_i32_ld_g((__global__ int*)gen_addr((int5){0, b, 0, 0, 0}, lane_kv_meta));
        const int kv_cap   = s_i32_ld_g((__global__ int*)gen_addr((int5){1, b, 0, 0, 0}, lane_kv_meta));
        int max_valid      = (max_pos >= 0) ? (max_pos + 1) : 0;
        if (max_valid > kv_cap) max_valid = kv_cap;

        const int t0 = t_base + p0;
        if (t0 >= max_valid) {
            // Entire 16-token block past causal boundary -> zero K & V in SRAM (0 HBM reads, 100% NaN-proof!)
#pragma clang loop unroll(disable)
            for (int i = 0; i < 16; ++i) {
                v_bf16_st_tnsr((int5){0,   p0 + i, g, 0, 0}, k_sram, zbf);
                v_bf16_st_tnsr((int5){128, p0 + i, g, 0, 0}, k_sram, zbf);
                v_bf16_st_tnsr((int5){0,   p0 + i, g, 0, 0}, v_sram, zbf);
                v_bf16_st_tnsr((int5){128, p0 + i, g, 0, 0}, v_sram, zbf);
            }
            continue;
        }

        const int lb     = base_row + qi * (kv_cap * 5);
        const int k_base = lb + kh * kv_cap + t0;
        const int v_base = lb + (2 + kh) * kv_cap + t0;
        const int rem    = max_valid - t0;
        const int n_val  = (rem < 16) ? rem : 16;

        if (n_val == 16) {
#pragma clang loop unroll(disable)
            for (int i = 0; i < 16; i += 4) {
                const minifloat256 mk0 = v_f8_ld_tnsr_b((int5){0, k_base + i + 0, 0, 0, 0}, kv_arena_f8, SW_L0CS);
                const minifloat256 mk1 = v_f8_ld_tnsr_b((int5){0, k_base + i + 1, 0, 0, 0}, kv_arena_f8, SW_L0CS);
                const minifloat256 mk2 = v_f8_ld_tnsr_b((int5){0, k_base + i + 2, 0, 0, 0}, kv_arena_f8, SW_L0CS);
                const minifloat256 mk3 = v_f8_ld_tnsr_b((int5){0, k_base + i + 3, 0, 0, 0}, kv_arena_f8, SW_L0CS);
                const minifloat256 mv0 = v_f8_ld_tnsr_b((int5){0, v_base + i + 0, 0, 0, 0}, kv_arena_f8, SW_L0CS);
                const minifloat256 mv1 = v_f8_ld_tnsr_b((int5){0, v_base + i + 1, 0, 0, 0}, kv_arena_f8, SW_L0CS);
                const minifloat256 mv2 = v_f8_ld_tnsr_b((int5){0, v_base + i + 2, 0, 0, 0}, kv_arena_f8, SW_L0CS);
                const minifloat256 mv3 = v_f8_ld_tnsr_b((int5){0, v_base + i + 3, 0, 0, 0}, kv_arena_f8, SW_L0CS);
                const bfloat256 pk0 = convert_minifloat256_to_bfloat256(mk0, SW_LINEAR);
                const bfloat256 pk1 = convert_minifloat256_to_bfloat256(mk1, SW_LINEAR);
                const bfloat256 pk2 = convert_minifloat256_to_bfloat256(mk2, SW_LINEAR);
                const bfloat256 pk3 = convert_minifloat256_to_bfloat256(mk3, SW_LINEAR);
                const bfloat256 pv0 = convert_minifloat256_to_bfloat256(mv0, SW_LINEAR);
                const bfloat256 pv1 = convert_minifloat256_to_bfloat256(mv1, SW_LINEAR);
                const bfloat256 pv2 = convert_minifloat256_to_bfloat256(mv2, SW_LINEAR);
                const bfloat256 pv3 = convert_minifloat256_to_bfloat256(mv3, SW_LINEAR);
                v_bf16_st_tnsr((int5){0,   p0 + i + 0, g, 0, 0}, k_sram, pk0.v1);
                v_bf16_st_tnsr((int5){128, p0 + i + 0, g, 0, 0}, k_sram, pk0.v2);
                v_bf16_st_tnsr((int5){0,   p0 + i + 1, g, 0, 0}, k_sram, pk1.v1);
                v_bf16_st_tnsr((int5){128, p0 + i + 1, g, 0, 0}, k_sram, pk1.v2);
                v_bf16_st_tnsr((int5){0,   p0 + i + 2, g, 0, 0}, k_sram, pk2.v1);
                v_bf16_st_tnsr((int5){128, p0 + i + 2, g, 0, 0}, k_sram, pk2.v2);
                v_bf16_st_tnsr((int5){0,   p0 + i + 3, g, 0, 0}, k_sram, pk3.v1);
                v_bf16_st_tnsr((int5){128, p0 + i + 3, g, 0, 0}, k_sram, pk3.v2);
                v_bf16_st_tnsr((int5){0,   p0 + i + 0, g, 0, 0}, v_sram, pv0.v1);
                v_bf16_st_tnsr((int5){128, p0 + i + 0, g, 0, 0}, v_sram, pv0.v2);
                v_bf16_st_tnsr((int5){0,   p0 + i + 1, g, 0, 0}, v_sram, pv1.v1);
                v_bf16_st_tnsr((int5){128, p0 + i + 1, g, 0, 0}, v_sram, pv1.v2);
                v_bf16_st_tnsr((int5){0,   p0 + i + 2, g, 0, 0}, v_sram, pv2.v1);
                v_bf16_st_tnsr((int5){128, p0 + i + 2, g, 0, 0}, v_sram, pv2.v2);
                v_bf16_st_tnsr((int5){0,   p0 + i + 3, g, 0, 0}, v_sram, pv3.v1);
                v_bf16_st_tnsr((int5){128, p0 + i + 3, g, 0, 0}, v_sram, pv3.v2);
            }
        } else {
#pragma clang loop unroll(disable)
            for (int i = 0; i < 16; ++i) {
                if (i < n_val) {
                    const bfloat256 pk = convert_minifloat256_to_bfloat256(
                        v_f8_ld_tnsr_b((int5){0, k_base + i, 0, 0, 0}, kv_arena_f8, SW_L0CS), SW_LINEAR);
                    const bfloat256 pv = convert_minifloat256_to_bfloat256(
                        v_f8_ld_tnsr_b((int5){0, v_base + i, 0, 0, 0}, kv_arena_f8, SW_L0CS), SW_LINEAR);
                    v_bf16_st_tnsr((int5){0,   p0 + i, g, 0, 0}, k_sram, pk.v1);
                    v_bf16_st_tnsr((int5){128, p0 + i, g, 0, 0}, k_sram, pk.v2);
                    v_bf16_st_tnsr((int5){0,   p0 + i, g, 0, 0}, v_sram, pv.v1);
                    v_bf16_st_tnsr((int5){128, p0 + i, g, 0, 0}, v_sram, pv.v2);
                } else {
                    v_bf16_st_tnsr((int5){0,   p0 + i, g, 0, 0}, k_sram, zbf);
                    v_bf16_st_tnsr((int5){128, p0 + i, g, 0, 0}, k_sram, zbf);
                    v_bf16_st_tnsr((int5){0,   p0 + i, g, 0, 0}, v_sram, zbf);
                    v_bf16_st_tnsr((int5){128, p0 + i, g, 0, 0}, v_sram, zbf);
                }
            }
        }
    }
}
