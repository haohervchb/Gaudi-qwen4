// SPDX-License-Identifier: Apache-2.0
// Track 2 Decode V3 Kernel: 24-TPC Hot-Expert Activation Gather for Hybrid MME+TPC Batched MoE.
//
// Gathers `x_f8[src_tok]` -> `x_pool[row_off + j]` and `x_s[0, src_tok]` -> `xs_pool[0, row_off + j]`
// for all `N_hot` MME slots, zero-padding rows `j in [cnt .. cap)`.
//
// `hot_hdr` layout: I32 [8, N_hot]:
//   [0, sl] = eid (0..255, or -1 if unused)
//   [1, sl] = cnt (0..cap)
//   [2, sl] = cap (8, 16, or 32)
//   [3, sl] = row_off
//   [4, sl] = tok_off (starting offset in `hot_toks`)
//   [5, sl] = y_begin (starting row in `A.y_f32`)
//
// Tensors (6 <= 16 TPC limit, dim 0 fastest):
//   0  x_f8      F8   [2048, T]
//   1  x_s       F32  [64, T]
//   2  hot_hdr   I32  [8, N_hot]
//   3  hot_toks  I32  [512]
//   4  x_pool    F8   [2048, total_rows]
//   5  xs_pool   F32  [64, total_rows]
// SRFs (1): S0 int n_hot
// Grid: dim 1 = sl in [0 .. n_hot) on 24 TPCs.
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor x_f8, tensor x_s, tensor hot_hdr, tensor hot_toks,
          tensor x_pool, tensor xs_pool, int n_hot) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const uchar256 z_u8 = (uchar256)0u;
    const minifloat256 z_f8 = *((const minifloat256*)&z_u8);

#pragma clang loop unroll(disable)
    for (int sl = start[1]; sl < end[1]; ++sl) {
        if (sl >= n_hot) break;
        const int eid     = s_i32_ld_g((__global__ int*)gen_addr((int5){0, sl, 0, 0, 0}, hot_hdr));
        const int cnt     = s_i32_ld_g((__global__ int*)gen_addr((int5){1, sl, 0, 0, 0}, hot_hdr));
        const int cap     = s_i32_ld_g((__global__ int*)gen_addr((int5){2, sl, 0, 0, 0}, hot_hdr));
        const int row_off = s_i32_ld_g((__global__ int*)gen_addr((int5){3, sl, 0, 0, 0}, hot_hdr));
        const int tok_off = s_i32_ld_g((__global__ int*)gen_addr((int5){4, sl, 0, 0, 0}, hot_hdr));
        const int n_act   = (eid >= 0 && cnt > 0) ? cnt : 0;

#pragma clang loop unroll(disable)
        for (int j = 0; j < n_act; ++j) {
            const int tok = s_i32_ld_g((__global__ int*)gen_addr((int5){tok_off + j, 0, 0, 0, 0}, hot_toks));
            const int dst_r = row_off + j;
            const minifloat256 a0 = v_f8_ld_tnsr_b((int5){   0, tok, 0, 0, 0}, x_f8);
            const minifloat256 a1 = v_f8_ld_tnsr_b((int5){ 256, tok, 0, 0, 0}, x_f8);
            const minifloat256 a2 = v_f8_ld_tnsr_b((int5){ 512, tok, 0, 0, 0}, x_f8);
            const minifloat256 a3 = v_f8_ld_tnsr_b((int5){ 768, tok, 0, 0, 0}, x_f8);
            const minifloat256 a4 = v_f8_ld_tnsr_b((int5){1024, tok, 0, 0, 0}, x_f8);
            const minifloat256 a5 = v_f8_ld_tnsr_b((int5){1280, tok, 0, 0, 0}, x_f8);
            const minifloat256 a6 = v_f8_ld_tnsr_b((int5){1536, tok, 0, 0, 0}, x_f8);
            const minifloat256 a7 = v_f8_ld_tnsr_b((int5){1792, tok, 0, 0, 0}, x_f8);
            const float64 xs = v_f32_ld_tnsr_b((int5){0, tok, 0, 0, 0}, x_s);
            v_f8_st_tnsr((int5){   0, dst_r, 0, 0, 0}, x_pool, a0);
            v_f8_st_tnsr((int5){ 256, dst_r, 0, 0, 0}, x_pool, a1);
            v_f8_st_tnsr((int5){ 512, dst_r, 0, 0, 0}, x_pool, a2);
            v_f8_st_tnsr((int5){ 768, dst_r, 0, 0, 0}, x_pool, a3);
            v_f8_st_tnsr((int5){1024, dst_r, 0, 0, 0}, x_pool, a4);
            v_f8_st_tnsr((int5){1280, dst_r, 0, 0, 0}, x_pool, a5);
            v_f8_st_tnsr((int5){1536, dst_r, 0, 0, 0}, x_pool, a6);
            v_f8_st_tnsr((int5){1792, dst_r, 0, 0, 0}, x_pool, a7);
            v_f32_st_tnsr_partial((int5){0, dst_r, 0, 0, 0}, xs_pool, xs, 0, 0);
        }

#pragma clang loop unroll(disable)
        for (int j = n_act; j < cap; ++j) {
            const int dst_r = row_off + j;
            v_f8_st_tnsr((int5){   0, dst_r, 0, 0, 0}, x_pool, z_f8);
            v_f8_st_tnsr((int5){ 256, dst_r, 0, 0, 0}, x_pool, z_f8);
            v_f8_st_tnsr((int5){ 512, dst_r, 0, 0, 0}, x_pool, z_f8);
            v_f8_st_tnsr((int5){ 768, dst_r, 0, 0, 0}, x_pool, z_f8);
            v_f8_st_tnsr((int5){1024, dst_r, 0, 0, 0}, x_pool, z_f8);
            v_f8_st_tnsr((int5){1280, dst_r, 0, 0, 0}, x_pool, z_f8);
            v_f8_st_tnsr((int5){1536, dst_r, 0, 0, 0}, x_pool, z_f8);
            v_f8_st_tnsr((int5){1792, dst_r, 0, 0, 0}, x_pool, z_f8);
        }
    }
}
