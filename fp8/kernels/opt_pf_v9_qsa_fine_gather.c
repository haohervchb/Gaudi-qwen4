// SPDX-License-Identifier: Apache-2.0
// Prefill v9 Direct-SCAL Gaudi2 TPC-C Kernel:
//   8-Block-In-Flight Stage-2A Fine Indexer `comp_k_f8` Gather (`opt_pf_v9_qsa_fine_gather.o`).
//
// Gathers `M_sel` selected compressed-K FP8 rows (`128 B = 32 i32`) per tile for `B_f` tiles
// from HBM `comp_k_f8[32, comp_cap]` (viewed as I32!) into SRAM `s_fk[32, M_sel, B_f]`.
//
// Tensors (3, dim 0 fastest):
//   0 union_blks  I32 [U_cap, N_tiles]      (SRAM top!)
//   1 comp_k_i32  I32 [32, comp_cap]        (HBM! 128B FP8 row = 32 i32)
//   2 s_fk_i32    I32 [32, M_sel, B_f]      (SRAM!)
// SRFs (3): S0 int g0, S1 int M_sel (768 or 1024), S2 int B_f (1..16).
// Grid: dim 1 = ch in [0 .. B_f * (M_sel / 16)) -> add_tpc(..., B_f * (M_sel / 16), 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

static inline int v9fg_blk(tensor union_blks, int j, int g, int comp_cap) {
    const int b = s_i32_ld_g((__global__ int*)gen_addr((int5){j, g, 0, 0, 0}, union_blks));
    return ((unsigned int)b < (unsigned int)comp_cap) ? b : 0;
}

void main(tensor union_blks, tensor comp_k_i32, tensor s_fk_i32, int g0, int M_sel, int B_f) {
    if (g0 == 0) {
        cache_invalidate(SW_D);
    }

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int comp_cap = get_dim_size(comp_k_i32, 1);
    const int c_per_bi = M_sel >> 4;  // 48 (M_sel=768) or 64 (M_sel=1024)
    const int n_tiles  = get_dim_size(union_blks, 1);
    (void)B_f;

    #pragma clang loop unroll(disable)
    for (int ch = start[1]; ch < end[1]; ++ch) {
        int bi, c_loc;
        if (c_per_bi == 64) {
            bi    = ch >> 6;
            c_loc = ch & 63;
        } else {
            // c_per_bi == 48 (M_sel=768): fast reciprocal multiply (valid for ch < 2048)
            bi    = (ch * 1366) >> 16;
            c_loc = ch - bi * 48;
            if (c_loc >= 48) { ++bi; c_loc -= 48; }
        }
        const int g = g0 + bi;
        if (g >= n_tiles) continue;
        const int j0 = c_loc << 4;

        // 8-block-in-flight software-pipelined gather of 16 blocks (j0 .. j0 + 15)
        const int b0 = v9fg_blk(union_blks, j0 + 0, g, comp_cap);
        const int b1 = v9fg_blk(union_blks, j0 + 1, g, comp_cap);
        const int b2 = v9fg_blk(union_blks, j0 + 2, g, comp_cap);
        const int b3 = v9fg_blk(union_blks, j0 + 3, g, comp_cap);
        const int b4 = v9fg_blk(union_blks, j0 + 4, g, comp_cap);
        const int b5 = v9fg_blk(union_blks, j0 + 5, g, comp_cap);
        const int b6 = v9fg_blk(union_blks, j0 + 6, g, comp_cap);
        const int b7 = v9fg_blk(union_blks, j0 + 7, g, comp_cap);

        const int64 v0 = v_i32_ld_tnsr_partial_b((int5){0, b0, 0, 0, 0}, comp_k_i32, 31, 0, SW_L0CS, (int64)0);
        const int64 v1 = v_i32_ld_tnsr_partial_b((int5){0, b1, 0, 0, 0}, comp_k_i32, 31, 0, SW_L0CS, (int64)0);
        const int64 v2 = v_i32_ld_tnsr_partial_b((int5){0, b2, 0, 0, 0}, comp_k_i32, 31, 0, SW_L0CS, (int64)0);
        const int64 v3 = v_i32_ld_tnsr_partial_b((int5){0, b3, 0, 0, 0}, comp_k_i32, 31, 0, SW_L0CS, (int64)0);
        const int64 v4 = v_i32_ld_tnsr_partial_b((int5){0, b4, 0, 0, 0}, comp_k_i32, 31, 0, SW_L0CS, (int64)0);
        const int64 v5 = v_i32_ld_tnsr_partial_b((int5){0, b5, 0, 0, 0}, comp_k_i32, 31, 0, SW_L0CS, (int64)0);
        const int64 v6 = v_i32_ld_tnsr_partial_b((int5){0, b6, 0, 0, 0}, comp_k_i32, 31, 0, SW_L0CS, (int64)0);
        const int64 v7 = v_i32_ld_tnsr_partial_b((int5){0, b7, 0, 0, 0}, comp_k_i32, 31, 0, SW_L0CS, (int64)0);

        const int b8  = v9fg_blk(union_blks, j0 +  8, g, comp_cap);
        const int b9  = v9fg_blk(union_blks, j0 +  9, g, comp_cap);
        const int b10 = v9fg_blk(union_blks, j0 + 10, g, comp_cap);
        const int b11 = v9fg_blk(union_blks, j0 + 11, g, comp_cap);
        const int b12 = v9fg_blk(union_blks, j0 + 12, g, comp_cap);
        const int b13 = v9fg_blk(union_blks, j0 + 13, g, comp_cap);
        const int b14 = v9fg_blk(union_blks, j0 + 14, g, comp_cap);
        const int b15 = v9fg_blk(union_blks, j0 + 15, g, comp_cap);

        const int64 v8  = v_i32_ld_tnsr_partial_b((int5){0, b8,  0, 0, 0}, comp_k_i32, 31, 0, SW_L0CS, (int64)0);
        const int64 v9  = v_i32_ld_tnsr_partial_b((int5){0, b9,  0, 0, 0}, comp_k_i32, 31, 0, SW_L0CS, (int64)0);
        const int64 v10 = v_i32_ld_tnsr_partial_b((int5){0, b10, 0, 0, 0}, comp_k_i32, 31, 0, SW_L0CS, (int64)0);
        const int64 v11 = v_i32_ld_tnsr_partial_b((int5){0, b11, 0, 0, 0}, comp_k_i32, 31, 0, SW_L0CS, (int64)0);
        const int64 v12 = v_i32_ld_tnsr_partial_b((int5){0, b12, 0, 0, 0}, comp_k_i32, 31, 0, SW_L0CS, (int64)0);
        const int64 v13 = v_i32_ld_tnsr_partial_b((int5){0, b13, 0, 0, 0}, comp_k_i32, 31, 0, SW_L0CS, (int64)0);
        const int64 v14 = v_i32_ld_tnsr_partial_b((int5){0, b14, 0, 0, 0}, comp_k_i32, 31, 0, SW_L0CS, (int64)0);
        const int64 v15 = v_i32_ld_tnsr_partial_b((int5){0, b15, 0, 0, 0}, comp_k_i32, 31, 0, SW_L0CS, (int64)0);

        v_i32_st_tnsr_partial((int5){0, j0 +  0, bi, 0, 0}, s_fk_i32, v0,  31, 0);
        v_i32_st_tnsr_partial((int5){0, j0 +  1, bi, 0, 0}, s_fk_i32, v1,  31, 0);
        v_i32_st_tnsr_partial((int5){0, j0 +  2, bi, 0, 0}, s_fk_i32, v2,  31, 0);
        v_i32_st_tnsr_partial((int5){0, j0 +  3, bi, 0, 0}, s_fk_i32, v3,  31, 0);
        v_i32_st_tnsr_partial((int5){0, j0 +  4, bi, 0, 0}, s_fk_i32, v4,  31, 0);
        v_i32_st_tnsr_partial((int5){0, j0 +  5, bi, 0, 0}, s_fk_i32, v5,  31, 0);
        v_i32_st_tnsr_partial((int5){0, j0 +  6, bi, 0, 0}, s_fk_i32, v6,  31, 0);
        v_i32_st_tnsr_partial((int5){0, j0 +  7, bi, 0, 0}, s_fk_i32, v7,  31, 0);
        v_i32_st_tnsr_partial((int5){0, j0 +  8, bi, 0, 0}, s_fk_i32, v8,  31, 0);
        v_i32_st_tnsr_partial((int5){0, j0 +  9, bi, 0, 0}, s_fk_i32, v9,  31, 0);
        v_i32_st_tnsr_partial((int5){0, j0 + 10, bi, 0, 0}, s_fk_i32, v10, 31, 0);
        v_i32_st_tnsr_partial((int5){0, j0 + 11, bi, 0, 0}, s_fk_i32, v11, 31, 0);
        v_i32_st_tnsr_partial((int5){0, j0 + 12, bi, 0, 0}, s_fk_i32, v12, 31, 0);
        v_i32_st_tnsr_partial((int5){0, j0 + 13, bi, 0, 0}, s_fk_i32, v13, 31, 0);
        v_i32_st_tnsr_partial((int5){0, j0 + 14, bi, 0, 0}, s_fk_i32, v14, 31, 0);
        v_i32_st_tnsr_partial((int5){0, j0 + 15, bi, 0, 0}, s_fk_i32, v15, 31, 0);
    }
}
