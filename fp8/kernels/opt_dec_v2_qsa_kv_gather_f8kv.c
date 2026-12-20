// SPDX-License-Identifier: Apache-2.0
// Stage 2 Decode V2 Kernel — Full Direct Zero-Scale FP8 KV Cache (`opt_dec_v2_qsa_kv_gather_f8kv.o`):
//   24-TPC Zero-Stall Explicit 2-Block Ping-Pong W=2048 Union KV Tile Gather reading 1-byte FP8 `k_cache` & `v_cache`
//   (2.0 MiB vs 4.0 MiB HBM read = 2x less HBM BW -> >2x faster!) and upcasting on-the-fly via 2-instruction Gaudi2
//   hardware `ld_tnsr UNPCK_8_TO_16 unpack` + `convert.f8_143 all_lanes` into BF16 SRAM `k_sram` / `v_sram`!
//
// Tensors (6, dim 0 fastest — identical ABI to `opt_dec_v2_qsa_kv_gather.c` except k_cache/v_cache are F8!):
//   0 k_cache     F8   [256, kv_cap, 2]
//   1 v_cache     F8   [256, kv_cap, 2]
//   2 union_blks  I32  [4096]
//   3 union_meta  I32  [64]
//   4 k_sram      BF16 [256, 2048, 2]
//   5 v_sram      BF16 [256, 2048, 2]
// SRFs (1): S0 int tile_id (0 or 1)
// Index space: dim 1 = tid in [0 .. 24) -> add_tpc(..., 24, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define DKVG_LD4(SRC, KH, CACHE, P0, P1, P2, P3) do {                                                        \
    (P0) = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, (SRC) + 0, (KH), 0, 0}, (CACHE)), SW_LINEAR); \
    (P1) = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, (SRC) + 1, (KH), 0, 0}, (CACHE)), SW_LINEAR); \
    (P2) = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, (SRC) + 2, (KH), 0, 0}, (CACHE)), SW_LINEAR); \
    (P3) = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, (SRC) + 3, (KH), 0, 0}, (CACHE)), SW_LINEAR); \
} while (0)

#define DKVG_ST4(DST, KH, SRAM, P0, P1, P2, P3) do {            \
    v_bf16_st_tnsr((int5){  0, (DST) + 0, (KH), 0, 0}, (SRAM), (P0).v1); \
    v_bf16_st_tnsr((int5){128, (DST) + 0, (KH), 0, 0}, (SRAM), (P0).v2); \
    v_bf16_st_tnsr((int5){  0, (DST) + 1, (KH), 0, 0}, (SRAM), (P1).v1); \
    v_bf16_st_tnsr((int5){128, (DST) + 1, (KH), 0, 0}, (SRAM), (P1).v2); \
    v_bf16_st_tnsr((int5){  0, (DST) + 2, (KH), 0, 0}, (SRAM), (P2).v1); \
    v_bf16_st_tnsr((int5){128, (DST) + 2, (KH), 0, 0}, (SRAM), (P2).v2); \
    v_bf16_st_tnsr((int5){  0, (DST) + 3, (KH), 0, 0}, (SRAM), (P3).v1); \
    v_bf16_st_tnsr((int5){128, (DST) + 3, (KH), 0, 0}, (SRAM), (P3).v2); \
} while (0)

// Explicit 2-way alternating ping-pong (ZERO phi copy -> distinct %D0..%D6 vs %D8..%D14 registers!).
static inline void dkvg_stream_pingpong(tensor union_blks, tensor cache, tensor sram,
                                        int u_base, int valid_blks, int kh, int lane) {
    int lb = lane;
    if (lb + 12 < valid_blks) {
        bfloat256 a0, a1, a2, a3, b0, b1, b2, b3;
        const int s0 = s_i32_ld_g((__global__ int*)gen_addr((int5){u_base + lb, 0, 0, 0, 0}, union_blks)) << 2;
        DKVG_LD4(s0, kh, cache, a0, a1, a2, a3);
        const int lb_lim = valid_blks - 24;
        #pragma clang loop unroll(disable)
        for (; lb < lb_lim; lb += 24) {
            const int s1 = s_i32_ld_g((__global__ int*)gen_addr((int5){u_base + lb + 12, 0, 0, 0, 0}, union_blks)) << 2;
            const int s2 = s_i32_ld_g((__global__ int*)gen_addr((int5){u_base + lb + 24, 0, 0, 0, 0}, union_blks)) << 2;
            DKVG_LD4(s1, kh, cache, b0, b1, b2, b3);
            DKVG_ST4(lb << 2, kh, sram, a0, a1, a2, a3);
            DKVG_LD4(s2, kh, cache, a0, a1, a2, a3);
            DKVG_ST4((lb + 12) << 2, kh, sram, b0, b1, b2, b3);
        }
        DKVG_ST4(lb << 2, kh, sram, a0, a1, a2, a3);
        lb += 12;
    }
    #pragma clang loop unroll(disable)
    for (; lb < valid_blks; lb += 12) {
        bfloat256 a0, a1, a2, a3;
        const int sj = s_i32_ld_g((__global__ int*)gen_addr((int5){u_base + lb, 0, 0, 0, 0}, union_blks)) << 2;
        DKVG_LD4(sj, kh, cache, a0, a1, a2, a3);
        DKVG_ST4(lb << 2, kh, sram, a0, a1, a2, a3);
    }
}

void main(tensor k_cache, tensor v_cache, tensor union_blks, tensor union_meta,
          tensor k_sram, tensor v_sram, int tile_id) {
    const int tid = get_index_space_offset()[1];
    if (tid < 0 || tid >= 24) return;

    const int U = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, union_meta));
    const int u_base = tile_id << 9;  // tile_id * 512 blocks (= 2048 tokens!)
    if (u_base >= U) return;

    const int valid_blks = (U - u_base >= 512) ? 512 : (U - u_base);
    const bfloat128 zbf = (bfloat128)0;

    // 12 cores per KV head (tid 0..11 -> kh=0, tid 12..23 -> kh=1) for contiguous union_blks prefetch & 2-block ping-pong!
    const int kh   = (tid >= 12) ? 1 : 0;
    const int lane = (kh == 0) ? tid : (tid - 12);

    #pragma clang loop unroll(disable)
    for (int p = 0; p < valid_blks; p += 16) {
        prefetch((__global__ void*)gen_addr((int5){u_base + p, 0, 0, 0, 0}, union_blks));
    }

    dkvg_stream_pingpong(union_blks, k_cache, k_sram, u_base, valid_blks, kh, lane);
    dkvg_stream_pingpong(union_blks, v_cache, v_sram, u_base, valid_blks, kh, lane);

    // Zero padded slots [valid_blks .. 511] in SRAM (zero HBM reads!)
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
