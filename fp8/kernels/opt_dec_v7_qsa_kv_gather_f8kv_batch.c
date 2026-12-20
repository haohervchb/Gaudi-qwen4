// SPDX-License-Identifier: Apache-2.0
// Decode V7 Zero-Patch 24-TPC FP8 KV Tile Gather (Buddy Arena + `SW_L0CS` + `cache_invalidate(SW_D)`):
//   Reads 1-byte FP8 K & V directly from contiguous `kv_arena_f8` indexed by `lane_kv_meta[0..1, bi]`
//   (ZERO per-slot ECB descriptor patching!) and upcasts to BF16 SRAM `k_sram` / `v_sram` (W=2048).
//
// Tensors (6, dim 0 fastest):
//   0 kv_arena_f8   F8   [256, arena_rows]
//   1 union_blks    I32  [4096, B]
//   2 union_meta    I32  [64, B]
//   3 k_sram        BF16 [256, 2048, 2]
//   4 v_sram        BF16 [256, 2048, 2]
//   5 lane_kv_meta  I32  [4, 16]          ([0, bi] = base_row, [1, bi] = kv_cap, [2, bi] = layer_stride, [3, bi] = v_off)
// SRFs (3): S0 int tile_id, S1 int bi, S2 int qi
// Index space: dim 1 = tid in [0 .. 24) -> add_tpc(..., 24, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define DKVG7A_LD4(ROW, ARENA, P0, P1, P2, P3) do {                                                              \
    (P0) = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, (ROW) + 0, 0, 0, 0}, (ARENA), SW_L0CS), SW_LINEAR); \
    (P1) = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, (ROW) + 1, 0, 0, 0}, (ARENA), SW_L0CS), SW_LINEAR); \
    (P2) = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, (ROW) + 2, 0, 0, 0}, (ARENA), SW_L0CS), SW_LINEAR); \
    (P3) = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, (ROW) + 3, 0, 0, 0}, (ARENA), SW_L0CS), SW_LINEAR); \
} while (0)

#define DKVG7A_ST4(DST, KH, SRAM, P0, P1, P2, P3) do {            \
    v_bf16_st_tnsr((int5){  0, (DST) + 0, (KH), 0, 0}, (SRAM), (P0).v1); \
    v_bf16_st_tnsr((int5){128, (DST) + 0, (KH), 0, 0}, (SRAM), (P0).v2); \
    v_bf16_st_tnsr((int5){  0, (DST) + 1, (KH), 0, 0}, (SRAM), (P1).v1); \
    v_bf16_st_tnsr((int5){128, (DST) + 1, (KH), 0, 0}, (SRAM), (P1).v2); \
    v_bf16_st_tnsr((int5){  0, (DST) + 2, (KH), 0, 0}, (SRAM), (P2).v1); \
    v_bf16_st_tnsr((int5){128, (DST) + 2, (KH), 0, 0}, (SRAM), (P2).v2); \
    v_bf16_st_tnsr((int5){  0, (DST) + 3, (KH), 0, 0}, (SRAM), (P3).v1); \
    v_bf16_st_tnsr((int5){128, (DST) + 3, (KH), 0, 0}, (SRAM), (P3).v2); \
} while (0)

static inline void dkvg7a_stream_pingpong(tensor union_blks, tensor arena, tensor sram,
                                          int base_row_h, int bi, int u_base, int valid_blks, int kh, int lane) {
    int lb = lane;
    if (lb + 12 < valid_blks) {
        bfloat256 a0, a1, a2, a3, b0, b1, b2, b3;
        const int s0 = s_i32_ld_g((__global__ int*)gen_addr((int5){u_base + lb, bi, 0, 0, 0}, union_blks)) << 2;
        DKVG7A_LD4(base_row_h + s0, arena, a0, a1, a2, a3);
        const int lb_lim = valid_blks - 24;
        #pragma clang loop unroll(disable)
        for (; lb < lb_lim; lb += 24) {
            const int s1 = s_i32_ld_g((__global__ int*)gen_addr((int5){u_base + lb + 12, bi, 0, 0, 0}, union_blks)) << 2;
            const int s2 = s_i32_ld_g((__global__ int*)gen_addr((int5){u_base + lb + 24, bi, 0, 0, 0}, union_blks)) << 2;
            DKVG7A_LD4(base_row_h + s1, arena, b0, b1, b2, b3);
            DKVG7A_ST4(lb << 2, kh, sram, a0, a1, a2, a3);
            DKVG7A_LD4(base_row_h + s2, arena, a0, a1, a2, a3);
            DKVG7A_ST4((lb + 12) << 2, kh, sram, b0, b1, b2, b3);
        }
        DKVG7A_ST4(lb << 2, kh, sram, a0, a1, a2, a3);
        lb += 12;
    }
    #pragma clang loop unroll(disable)
    for (; lb < valid_blks; lb += 12) {
        bfloat256 a0, a1, a2, a3;
        const int sj = s_i32_ld_g((__global__ int*)gen_addr((int5){u_base + lb, bi, 0, 0, 0}, union_blks)) << 2;
        DKVG7A_LD4(base_row_h + sj, arena, a0, a1, a2, a3);
        DKVG7A_ST4(lb << 2, kh, sram, a0, a1, a2, a3);
    }
}

void main(tensor kv_arena_f8, tensor union_blks, tensor union_meta,
          tensor k_sram, tensor v_sram, tensor lane_kv_meta,
          int tile_id, int bi, int qi) {
    cache_invalidate(SW_D);
    const int tid = get_index_space_offset()[1];
    if (tid < 0 || tid >= 24) return;

    const int U = s_i32_ld_g((__global__ int*)gen_addr((int5){0, bi, 0, 0, 0}, union_meta));
    const int u_base = tile_id << 9;  // tile_id * 512 blocks (= 2048 tokens!)
    if (u_base >= U) return;

    const int valid_blks = (U - u_base >= 512) ? 512 : (U - u_base);
    const bfloat128 zbf = (bfloat128)0;

    const int kh   = (tid >= 12) ? 1 : 0;
    const int lane = (kh == 0) ? tid : (tid - 12);

    const int base_row     = s_i32_ld_g((__global__ int*)gen_addr((int5){0, bi, 0, 0, 0}, lane_kv_meta));
    const int kv_cap       = s_i32_ld_g((__global__ int*)gen_addr((int5){1, bi, 0, 0, 0}, lane_kv_meta));
    const int layer_stride = s_i32_ld_g((__global__ int*)gen_addr((int5){2, bi, 0, 0, 0}, lane_kv_meta));
    const int v_off        = s_i32_ld_g((__global__ int*)gen_addr((int5){3, bi, 0, 0, 0}, lane_kv_meta));
    const int layer_base   = base_row + qi * layer_stride;
    const int k_base_row   = layer_base + kh * kv_cap;
    const int v_base_row   = layer_base + v_off + kh * kv_cap;

    #pragma clang loop unroll(disable)
    for (int p = 0; p < valid_blks; p += 16) {
        prefetch((__global__ void*)gen_addr((int5){u_base + p, bi, 0, 0, 0}, union_blks));
    }

    dkvg7a_stream_pingpong(union_blks, kv_arena_f8, k_sram, k_base_row, bi, u_base, valid_blks, kh, lane);
    dkvg7a_stream_pingpong(union_blks, kv_arena_f8, v_sram, v_base_row, bi, u_base, valid_blks, kh, lane);

    const int lb_pad0 = (valid_blks > lane) ? (((valid_blks - lane + 11) / 12) * 12 + lane) : lane;
    #pragma clang loop unroll(disable)
    for (int p = lb_pad0; p < 512; p += 12) {
        const int dst = p << 2;
        #pragma unroll 4
        for (int j = 0; j < 4; ++j) {
            v_bf16_st_tnsr((int5){  0, dst + j, kh, 0, 0}, k_sram, zbf);
            v_bf16_st_tnsr((int5){128, dst + j, kh, 0, 0}, k_sram, zbf);
            v_bf16_st_tnsr((int5){  0, dst + j, kh, 0, 0}, v_sram, zbf);
            v_bf16_st_tnsr((int5){128, dst + j, kh, 0, 0}, v_sram, zbf);
        }
    }
}
