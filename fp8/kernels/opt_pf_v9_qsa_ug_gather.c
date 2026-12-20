// SPDX-License-Identifier: Apache-2.0
// Prefill v9 Direct-SCAL Gaudi2 TPC-C Kernel:
//   Fused K+V 2-Block-In-Flight Union-Gather for G in {32, 64, 128}, K_blks in {768, 1024},
//   B_ug in {1, 2, 4} (`split_kh`), FP8 & BF16-V (`opt_pf_v9_qsa_ug_gather.o`).
//
// Tensors (9, dim 0 fastest):
//   0 work_meta  I32  [stride, n_work]
//   1 union_blks I32  [U_cap, n_groups]
//   2 q_grp      F8   [256, 8*T_chunk, 2]
//   3 k_cache    F8   [256, kv_cap, 2]
//   4 v_cache    F8   [256, kv_cap, 2]
//   5 s_Q        F8   [256, M, B_ug]
//   6 s_K        F8   [256, K_t, B_ug]
//   7 s_V        F8   [256, K_t, B_ug]  (or BF16 [256, K_t, B_ug] iff flags & 2)
//   8 perm_idx   I32  [T_chunk]         (unread if !(flags & 1))
// Scalar SRFs (4):
//   S0 int w_idx
//   S1 int K_blks (768 or 1024)
//   S2 int M      (256, 512, or 1024)
//   S3 int flags  (bit 0: use_perm; bit 1: upcast_v_bf16; bit 2: split_kh [B_ug=1]; bit 3: force_inv)
// Grid: dim 1 = ch in [0 .. B_ug * (K_blks / 8)) -> add_tpc(..., B_ug * (K_blks / 8), 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

static inline int v9g_load_src(tensor union_blks, int blk_start, int j, int gid, int blk_cap) {
    const int b = s_i32_ld_g((__global__ int*)gen_addr((int5){blk_start + j, gid, 0, 0, 0}, union_blks));
    return ((unsigned int)b < (unsigned int)blk_cap) ? (b << 2) : 0;
}

static inline void v9g_stream_kv_f8_fused(tensor union_blks, tensor k_cache, tensor v_cache,
                                          tensor s_K, tensor s_V,
                                          int blk_start, int gid, int blk_cap, int kh, int bi,
                                          int jb_lo, int jb_valid_end, int jb_hi, minifloat256 zf8) {
    const int n_val = jb_valid_end - jb_lo;
    if (n_val >= 2) {
        const int s0 = v9g_load_src(union_blks, blk_start, jb_lo + 0, gid, blk_cap);
        const int s1 = v9g_load_src(union_blks, blk_start, jb_lo + 1, gid, blk_cap);
        minifloat256 k0 = v_f8_ld_tnsr_b((int5){0, s0 + 0, kh, 0, 0}, k_cache, SW_L0CS);
        minifloat256 k1 = v_f8_ld_tnsr_b((int5){0, s0 + 1, kh, 0, 0}, k_cache, SW_L0CS);
        minifloat256 k2 = v_f8_ld_tnsr_b((int5){0, s0 + 2, kh, 0, 0}, k_cache, SW_L0CS);
        minifloat256 k3 = v_f8_ld_tnsr_b((int5){0, s0 + 3, kh, 0, 0}, k_cache, SW_L0CS);
        minifloat256 v0 = v_f8_ld_tnsr_b((int5){0, s0 + 0, kh, 0, 0}, v_cache, SW_L0CS);
        minifloat256 v1 = v_f8_ld_tnsr_b((int5){0, s0 + 1, kh, 0, 0}, v_cache, SW_L0CS);
        minifloat256 v2 = v_f8_ld_tnsr_b((int5){0, s0 + 2, kh, 0, 0}, v_cache, SW_L0CS);
        minifloat256 v3 = v_f8_ld_tnsr_b((int5){0, s0 + 3, kh, 0, 0}, v_cache, SW_L0CS);

        minifloat256 nk0 = v_f8_ld_tnsr_b((int5){0, s1 + 0, kh, 0, 0}, k_cache, SW_L0CS);
        minifloat256 nk1 = v_f8_ld_tnsr_b((int5){0, s1 + 1, kh, 0, 0}, k_cache, SW_L0CS);
        minifloat256 nk2 = v_f8_ld_tnsr_b((int5){0, s1 + 2, kh, 0, 0}, k_cache, SW_L0CS);
        minifloat256 nk3 = v_f8_ld_tnsr_b((int5){0, s1 + 3, kh, 0, 0}, k_cache, SW_L0CS);
        minifloat256 nv0 = v_f8_ld_tnsr_b((int5){0, s1 + 0, kh, 0, 0}, v_cache, SW_L0CS);
        minifloat256 nv1 = v_f8_ld_tnsr_b((int5){0, s1 + 1, kh, 0, 0}, v_cache, SW_L0CS);
        minifloat256 nv2 = v_f8_ld_tnsr_b((int5){0, s1 + 2, kh, 0, 0}, v_cache, SW_L0CS);
        minifloat256 nv3 = v_f8_ld_tnsr_b((int5){0, s1 + 3, kh, 0, 0}, v_cache, SW_L0CS);

        const int j_pipe_end = jb_valid_end - 2;
        int j = jb_lo;
        // 3-blk-in-flight / 4-blk rotating FP8 stream (24-32 concurrent HBM reads, 0 spills!)
        #pragma clang loop unroll(disable)
        for (; j + 2 <= j_pipe_end; j += 2) {
            const int s2 = v9g_load_src(union_blks, blk_start, j + 2, gid, blk_cap);
            const int s3 = v9g_load_src(union_blks, blk_start, j + 3, gid, blk_cap);
            const minifloat256 ak0 = v_f8_ld_tnsr_b((int5){0, s2 + 0, kh, 0, 0}, k_cache, SW_L0CS);
            const minifloat256 ak1 = v_f8_ld_tnsr_b((int5){0, s2 + 1, kh, 0, 0}, k_cache, SW_L0CS);
            const minifloat256 ak2 = v_f8_ld_tnsr_b((int5){0, s2 + 2, kh, 0, 0}, k_cache, SW_L0CS);
            const minifloat256 ak3 = v_f8_ld_tnsr_b((int5){0, s2 + 3, kh, 0, 0}, k_cache, SW_L0CS);
            const minifloat256 av0 = v_f8_ld_tnsr_b((int5){0, s2 + 0, kh, 0, 0}, v_cache, SW_L0CS);
            const minifloat256 av1 = v_f8_ld_tnsr_b((int5){0, s2 + 1, kh, 0, 0}, v_cache, SW_L0CS);
            const minifloat256 av2 = v_f8_ld_tnsr_b((int5){0, s2 + 2, kh, 0, 0}, v_cache, SW_L0CS);
            const minifloat256 av3 = v_f8_ld_tnsr_b((int5){0, s2 + 3, kh, 0, 0}, v_cache, SW_L0CS);

            const int dj = j << 2;
            v_f8_st_tnsr((int5){0, dj + 0, bi, 0, 0}, s_K, k0);
            v_f8_st_tnsr((int5){0, dj + 1, bi, 0, 0}, s_K, k1);
            v_f8_st_tnsr((int5){0, dj + 2, bi, 0, 0}, s_K, k2);
            v_f8_st_tnsr((int5){0, dj + 3, bi, 0, 0}, s_K, k3);
            v_f8_st_tnsr((int5){0, dj + 0, bi, 0, 0}, s_V, v0);
            v_f8_st_tnsr((int5){0, dj + 1, bi, 0, 0}, s_V, v1);
            v_f8_st_tnsr((int5){0, dj + 2, bi, 0, 0}, s_V, v2);
            v_f8_st_tnsr((int5){0, dj + 3, bi, 0, 0}, s_V, v3);

            k0 = v_f8_ld_tnsr_b((int5){0, s3 + 0, kh, 0, 0}, k_cache, SW_L0CS);
            k1 = v_f8_ld_tnsr_b((int5){0, s3 + 1, kh, 0, 0}, k_cache, SW_L0CS);
            k2 = v_f8_ld_tnsr_b((int5){0, s3 + 2, kh, 0, 0}, k_cache, SW_L0CS);
            k3 = v_f8_ld_tnsr_b((int5){0, s3 + 3, kh, 0, 0}, k_cache, SW_L0CS);
            v0 = v_f8_ld_tnsr_b((int5){0, s3 + 0, kh, 0, 0}, v_cache, SW_L0CS);
            v1 = v_f8_ld_tnsr_b((int5){0, s3 + 1, kh, 0, 0}, v_cache, SW_L0CS);
            v2 = v_f8_ld_tnsr_b((int5){0, s3 + 2, kh, 0, 0}, v_cache, SW_L0CS);
            v3 = v_f8_ld_tnsr_b((int5){0, s3 + 3, kh, 0, 0}, v_cache, SW_L0CS);

            v_f8_st_tnsr((int5){0, dj + 4, bi, 0, 0}, s_K, nk0);
            v_f8_st_tnsr((int5){0, dj + 5, bi, 0, 0}, s_K, nk1);
            v_f8_st_tnsr((int5){0, dj + 6, bi, 0, 0}, s_K, nk2);
            v_f8_st_tnsr((int5){0, dj + 7, bi, 0, 0}, s_K, nk3);
            v_f8_st_tnsr((int5){0, dj + 4, bi, 0, 0}, s_V, nv0);
            v_f8_st_tnsr((int5){0, dj + 5, bi, 0, 0}, s_V, nv1);
            v_f8_st_tnsr((int5){0, dj + 6, bi, 0, 0}, s_V, nv2);
            v_f8_st_tnsr((int5){0, dj + 7, bi, 0, 0}, s_V, nv3);

            nk0 = k0; nk1 = k1; nk2 = k2; nk3 = k3;
            nv0 = v0; nv1 = v1; nv2 = v2; nv3 = v3;
            k0 = ak0; k1 = ak1; k2 = ak2; k3 = ak3;
            v0 = av0; v1 = av1; v2 = av2; v3 = av3;
        }
        if (j < j_pipe_end) {
            const int sn = v9g_load_src(union_blks, blk_start, j + 2, gid, blk_cap);
            const int dj = j << 2;
            v_f8_st_tnsr((int5){0, dj + 0, bi, 0, 0}, s_K, k0);
            v_f8_st_tnsr((int5){0, dj + 1, bi, 0, 0}, s_K, k1);
            v_f8_st_tnsr((int5){0, dj + 2, bi, 0, 0}, s_K, k2);
            v_f8_st_tnsr((int5){0, dj + 3, bi, 0, 0}, s_K, k3);
            v_f8_st_tnsr((int5){0, dj + 0, bi, 0, 0}, s_V, v0);
            v_f8_st_tnsr((int5){0, dj + 1, bi, 0, 0}, s_V, v1);
            v_f8_st_tnsr((int5){0, dj + 2, bi, 0, 0}, s_V, v2);
            v_f8_st_tnsr((int5){0, dj + 3, bi, 0, 0}, s_V, v3);
            k0 = nk0; k1 = nk1; k2 = nk2; k3 = nk3;
            v0 = nv0; v1 = nv1; v2 = nv2; v3 = nv3;
            nk0 = v_f8_ld_tnsr_b((int5){0, sn + 0, kh, 0, 0}, k_cache, SW_L0CS);
            nk1 = v_f8_ld_tnsr_b((int5){0, sn + 1, kh, 0, 0}, k_cache, SW_L0CS);
            nk2 = v_f8_ld_tnsr_b((int5){0, sn + 2, kh, 0, 0}, k_cache, SW_L0CS);
            nk3 = v_f8_ld_tnsr_b((int5){0, sn + 3, kh, 0, 0}, k_cache, SW_L0CS);
            nv0 = v_f8_ld_tnsr_b((int5){0, sn + 0, kh, 0, 0}, v_cache, SW_L0CS);
            nv1 = v_f8_ld_tnsr_b((int5){0, sn + 1, kh, 0, 0}, v_cache, SW_L0CS);
            nv2 = v_f8_ld_tnsr_b((int5){0, sn + 2, kh, 0, 0}, v_cache, SW_L0CS);
            nv3 = v_f8_ld_tnsr_b((int5){0, sn + 3, kh, 0, 0}, v_cache, SW_L0CS);
        }
        const int d0 = j_pipe_end << 2;
        v_f8_st_tnsr((int5){0, d0 + 0, bi, 0, 0}, s_K, k0);
        v_f8_st_tnsr((int5){0, d0 + 1, bi, 0, 0}, s_K, k1);
        v_f8_st_tnsr((int5){0, d0 + 2, bi, 0, 0}, s_K, k2);
        v_f8_st_tnsr((int5){0, d0 + 3, bi, 0, 0}, s_K, k3);
        v_f8_st_tnsr((int5){0, d0 + 0, bi, 0, 0}, s_V, v0);
        v_f8_st_tnsr((int5){0, d0 + 1, bi, 0, 0}, s_V, v1);
        v_f8_st_tnsr((int5){0, d0 + 2, bi, 0, 0}, s_V, v2);
        v_f8_st_tnsr((int5){0, d0 + 3, bi, 0, 0}, s_V, v3);
        const int d1 = (j_pipe_end + 1) << 2;
        v_f8_st_tnsr((int5){0, d1 + 0, bi, 0, 0}, s_K, nk0);
        v_f8_st_tnsr((int5){0, d1 + 1, bi, 0, 0}, s_K, nk1);
        v_f8_st_tnsr((int5){0, d1 + 2, bi, 0, 0}, s_K, nk2);
        v_f8_st_tnsr((int5){0, d1 + 3, bi, 0, 0}, s_K, nk3);
        v_f8_st_tnsr((int5){0, d1 + 0, bi, 0, 0}, s_V, nv0);
        v_f8_st_tnsr((int5){0, d1 + 1, bi, 0, 0}, s_V, nv1);
        v_f8_st_tnsr((int5){0, d1 + 2, bi, 0, 0}, s_V, nv2);
        v_f8_st_tnsr((int5){0, d1 + 3, bi, 0, 0}, s_V, nv3);
    } else if (n_val == 1) {
        const int s0 = v9g_load_src(union_blks, blk_start, jb_lo, gid, blk_cap);
        const minifloat256 k0 = v_f8_ld_tnsr_b((int5){0, s0 + 0, kh, 0, 0}, k_cache);
        const minifloat256 k1 = v_f8_ld_tnsr_b((int5){0, s0 + 1, kh, 0, 0}, k_cache);
        const minifloat256 k2 = v_f8_ld_tnsr_b((int5){0, s0 + 2, kh, 0, 0}, k_cache);
        const minifloat256 k3 = v_f8_ld_tnsr_b((int5){0, s0 + 3, kh, 0, 0}, k_cache);
        const minifloat256 v0 = v_f8_ld_tnsr_b((int5){0, s0 + 0, kh, 0, 0}, v_cache);
        const minifloat256 v1 = v_f8_ld_tnsr_b((int5){0, s0 + 1, kh, 0, 0}, v_cache);
        const minifloat256 v2 = v_f8_ld_tnsr_b((int5){0, s0 + 2, kh, 0, 0}, v_cache);
        const minifloat256 v3 = v_f8_ld_tnsr_b((int5){0, s0 + 3, kh, 0, 0}, v_cache);
        const int dj = jb_lo << 2;
        v_f8_st_tnsr((int5){0, dj + 0, bi, 0, 0}, s_K, k0);
        v_f8_st_tnsr((int5){0, dj + 1, bi, 0, 0}, s_K, k1);
        v_f8_st_tnsr((int5){0, dj + 2, bi, 0, 0}, s_K, k2);
        v_f8_st_tnsr((int5){0, dj + 3, bi, 0, 0}, s_K, k3);
        v_f8_st_tnsr((int5){0, dj + 0, bi, 0, 0}, s_V, v0);
        v_f8_st_tnsr((int5){0, dj + 1, bi, 0, 0}, s_V, v1);
        v_f8_st_tnsr((int5){0, dj + 2, bi, 0, 0}, s_V, v2);
        v_f8_st_tnsr((int5){0, dj + 3, bi, 0, 0}, s_V, v3);
    }
    #pragma clang loop unroll(disable)
    for (int j = jb_valid_end; j < jb_hi; ++j) {
        const int d = j << 2;
        v_f8_st_tnsr((int5){0, d + 0, bi, 0, 0}, s_K, zf8);
        v_f8_st_tnsr((int5){0, d + 1, bi, 0, 0}, s_K, zf8);
        v_f8_st_tnsr((int5){0, d + 2, bi, 0, 0}, s_K, zf8);
        v_f8_st_tnsr((int5){0, d + 3, bi, 0, 0}, s_K, zf8);
        v_f8_st_tnsr((int5){0, d + 0, bi, 0, 0}, s_V, zf8);
        v_f8_st_tnsr((int5){0, d + 1, bi, 0, 0}, s_V, zf8);
        v_f8_st_tnsr((int5){0, d + 2, bi, 0, 0}, s_V, zf8);
        v_f8_st_tnsr((int5){0, d + 3, bi, 0, 0}, s_V, zf8);
    }
}

static inline void v9g_stream_kv_upcast_v(tensor union_blks, tensor k_cache, tensor v_cache,
                                          tensor s_K, tensor s_V,
                                          int blk_start, int gid, int blk_cap, int kh, int bi,
                                          int jb_lo, int jb_valid_end, int jb_hi,
                                          minifloat256 zf8, bfloat128 zbf) {
    const int n_val = jb_valid_end - jb_lo;
    if (n_val >= 2) {
        const int s0 = v9g_load_src(union_blks, blk_start, jb_lo + 0, gid, blk_cap);
        const int s1 = v9g_load_src(union_blks, blk_start, jb_lo + 1, gid, blk_cap);
        minifloat256 k0 = v_f8_ld_tnsr_b((int5){0, s0 + 0, kh, 0, 0}, k_cache, SW_L0CS);
        minifloat256 k1 = v_f8_ld_tnsr_b((int5){0, s0 + 1, kh, 0, 0}, k_cache, SW_L0CS);
        minifloat256 k2 = v_f8_ld_tnsr_b((int5){0, s0 + 2, kh, 0, 0}, k_cache, SW_L0CS);
        minifloat256 k3 = v_f8_ld_tnsr_b((int5){0, s0 + 3, kh, 0, 0}, k_cache, SW_L0CS);
        minifloat256 v0 = v_f8_ld_tnsr_b((int5){0, s0 + 0, kh, 0, 0}, v_cache, SW_L0CS);
        minifloat256 v1 = v_f8_ld_tnsr_b((int5){0, s0 + 1, kh, 0, 0}, v_cache, SW_L0CS);
        minifloat256 v2 = v_f8_ld_tnsr_b((int5){0, s0 + 2, kh, 0, 0}, v_cache, SW_L0CS);
        minifloat256 v3 = v_f8_ld_tnsr_b((int5){0, s0 + 3, kh, 0, 0}, v_cache, SW_L0CS);

        minifloat256 nk0 = v_f8_ld_tnsr_b((int5){0, s1 + 0, kh, 0, 0}, k_cache, SW_L0CS);
        minifloat256 nk1 = v_f8_ld_tnsr_b((int5){0, s1 + 1, kh, 0, 0}, k_cache, SW_L0CS);
        minifloat256 nk2 = v_f8_ld_tnsr_b((int5){0, s1 + 2, kh, 0, 0}, k_cache, SW_L0CS);
        minifloat256 nk3 = v_f8_ld_tnsr_b((int5){0, s1 + 3, kh, 0, 0}, k_cache, SW_L0CS);
        minifloat256 nv0 = v_f8_ld_tnsr_b((int5){0, s1 + 0, kh, 0, 0}, v_cache, SW_L0CS);
        minifloat256 nv1 = v_f8_ld_tnsr_b((int5){0, s1 + 1, kh, 0, 0}, v_cache, SW_L0CS);
        minifloat256 nv2 = v_f8_ld_tnsr_b((int5){0, s1 + 2, kh, 0, 0}, v_cache, SW_L0CS);
        minifloat256 nv3 = v_f8_ld_tnsr_b((int5){0, s1 + 3, kh, 0, 0}, v_cache, SW_L0CS);

        const int j_pipe_end = jb_valid_end - 2;
        #pragma clang loop unroll(disable)
        for (int j = jb_lo; j < j_pipe_end; ++j) {
            const int sn = v9g_load_src(union_blks, blk_start, j + 2, gid, blk_cap);
            const int dj = j << 2;
            v_f8_st_tnsr((int5){0, dj + 0, bi, 0, 0}, s_K, k0);
            v_f8_st_tnsr((int5){0, dj + 1, bi, 0, 0}, s_K, k1);
            v_f8_st_tnsr((int5){0, dj + 2, bi, 0, 0}, s_K, k2);
            v_f8_st_tnsr((int5){0, dj + 3, bi, 0, 0}, s_K, k3);
            { const bfloat256 bv = convert_minifloat256_to_bfloat256(v0, SW_LINEAR);
              v_bf16_st_tnsr((int5){  0, dj + 0, bi, 0, 0}, s_V, bv.v1);
              v_bf16_st_tnsr((int5){128, dj + 0, bi, 0, 0}, s_V, bv.v2); }
            { const bfloat256 bv = convert_minifloat256_to_bfloat256(v1, SW_LINEAR);
              v_bf16_st_tnsr((int5){  0, dj + 1, bi, 0, 0}, s_V, bv.v1);
              v_bf16_st_tnsr((int5){128, dj + 1, bi, 0, 0}, s_V, bv.v2); }
            { const bfloat256 bv = convert_minifloat256_to_bfloat256(v2, SW_LINEAR);
              v_bf16_st_tnsr((int5){  0, dj + 2, bi, 0, 0}, s_V, bv.v1);
              v_bf16_st_tnsr((int5){128, dj + 2, bi, 0, 0}, s_V, bv.v2); }
            { const bfloat256 bv = convert_minifloat256_to_bfloat256(v3, SW_LINEAR);
              v_bf16_st_tnsr((int5){  0, dj + 3, bi, 0, 0}, s_V, bv.v1);
              v_bf16_st_tnsr((int5){128, dj + 3, bi, 0, 0}, s_V, bv.v2); }
            k0 = nk0; k1 = nk1; k2 = nk2; k3 = nk3;
            v0 = nv0; v1 = nv1; v2 = nv2; v3 = nv3;
            nk0 = v_f8_ld_tnsr_b((int5){0, sn + 0, kh, 0, 0}, k_cache, SW_L0CS);
            nk1 = v_f8_ld_tnsr_b((int5){0, sn + 1, kh, 0, 0}, k_cache, SW_L0CS);
            nk2 = v_f8_ld_tnsr_b((int5){0, sn + 2, kh, 0, 0}, k_cache, SW_L0CS);
            nk3 = v_f8_ld_tnsr_b((int5){0, sn + 3, kh, 0, 0}, k_cache, SW_L0CS);
            nv0 = v_f8_ld_tnsr_b((int5){0, sn + 0, kh, 0, 0}, v_cache, SW_L0CS);
            nv1 = v_f8_ld_tnsr_b((int5){0, sn + 1, kh, 0, 0}, v_cache, SW_L0CS);
            nv2 = v_f8_ld_tnsr_b((int5){0, sn + 2, kh, 0, 0}, v_cache, SW_L0CS);
            nv3 = v_f8_ld_tnsr_b((int5){0, sn + 3, kh, 0, 0}, v_cache, SW_L0CS);
        }
        const int d0 = j_pipe_end << 2;
        v_f8_st_tnsr((int5){0, d0 + 0, bi, 0, 0}, s_K, k0);
        v_f8_st_tnsr((int5){0, d0 + 1, bi, 0, 0}, s_K, k1);
        v_f8_st_tnsr((int5){0, d0 + 2, bi, 0, 0}, s_K, k2);
        v_f8_st_tnsr((int5){0, d0 + 3, bi, 0, 0}, s_K, k3);
        { const bfloat256 bv = convert_minifloat256_to_bfloat256(v0, SW_LINEAR);
          v_bf16_st_tnsr((int5){  0, d0 + 0, bi, 0, 0}, s_V, bv.v1);
          v_bf16_st_tnsr((int5){128, d0 + 0, bi, 0, 0}, s_V, bv.v2); }
        { const bfloat256 bv = convert_minifloat256_to_bfloat256(v1, SW_LINEAR);
          v_bf16_st_tnsr((int5){  0, d0 + 1, bi, 0, 0}, s_V, bv.v1);
          v_bf16_st_tnsr((int5){128, d0 + 1, bi, 0, 0}, s_V, bv.v2); }
        { const bfloat256 bv = convert_minifloat256_to_bfloat256(v2, SW_LINEAR);
          v_bf16_st_tnsr((int5){  0, d0 + 2, bi, 0, 0}, s_V, bv.v1);
          v_bf16_st_tnsr((int5){128, d0 + 2, bi, 0, 0}, s_V, bv.v2); }
        { const bfloat256 bv = convert_minifloat256_to_bfloat256(v3, SW_LINEAR);
          v_bf16_st_tnsr((int5){  0, d0 + 3, bi, 0, 0}, s_V, bv.v1);
          v_bf16_st_tnsr((int5){128, d0 + 3, bi, 0, 0}, s_V, bv.v2); }

        const int d1 = (j_pipe_end + 1) << 2;
        v_f8_st_tnsr((int5){0, d1 + 0, bi, 0, 0}, s_K, nk0);
        v_f8_st_tnsr((int5){0, d1 + 1, bi, 0, 0}, s_K, nk1);
        v_f8_st_tnsr((int5){0, d1 + 2, bi, 0, 0}, s_K, nk2);
        v_f8_st_tnsr((int5){0, d1 + 3, bi, 0, 0}, s_K, nk3);
        { const bfloat256 bv = convert_minifloat256_to_bfloat256(nv0, SW_LINEAR);
          v_bf16_st_tnsr((int5){  0, d1 + 0, bi, 0, 0}, s_V, bv.v1);
          v_bf16_st_tnsr((int5){128, d1 + 0, bi, 0, 0}, s_V, bv.v2); }
        { const bfloat256 bv = convert_minifloat256_to_bfloat256(nv1, SW_LINEAR);
          v_bf16_st_tnsr((int5){  0, d1 + 1, bi, 0, 0}, s_V, bv.v1);
          v_bf16_st_tnsr((int5){128, d1 + 1, bi, 0, 0}, s_V, bv.v2); }
        { const bfloat256 bv = convert_minifloat256_to_bfloat256(nv2, SW_LINEAR);
          v_bf16_st_tnsr((int5){  0, d1 + 2, bi, 0, 0}, s_V, bv.v1);
          v_bf16_st_tnsr((int5){128, d1 + 2, bi, 0, 0}, s_V, bv.v2); }
        { const bfloat256 bv = convert_minifloat256_to_bfloat256(nv3, SW_LINEAR);
          v_bf16_st_tnsr((int5){  0, d1 + 3, bi, 0, 0}, s_V, bv.v1);
          v_bf16_st_tnsr((int5){128, d1 + 3, bi, 0, 0}, s_V, bv.v2); }
    } else if (n_val == 1) {
        const int sj = v9g_load_src(union_blks, blk_start, jb_lo, gid, blk_cap);
        const minifloat256 k0 = v_f8_ld_tnsr_b((int5){0, sj + 0, kh, 0, 0}, k_cache);
        const minifloat256 k1 = v_f8_ld_tnsr_b((int5){0, sj + 1, kh, 0, 0}, k_cache);
        const minifloat256 k2 = v_f8_ld_tnsr_b((int5){0, sj + 2, kh, 0, 0}, k_cache);
        const minifloat256 k3 = v_f8_ld_tnsr_b((int5){0, sj + 3, kh, 0, 0}, k_cache);
        const bfloat256 v0 = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, sj + 0, kh, 0, 0}, v_cache), SW_LINEAR);
        const bfloat256 v1 = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, sj + 1, kh, 0, 0}, v_cache), SW_LINEAR);
        const bfloat256 v2 = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, sj + 2, kh, 0, 0}, v_cache), SW_LINEAR);
        const bfloat256 v3 = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, sj + 3, kh, 0, 0}, v_cache), SW_LINEAR);
        const int dj = jb_lo << 2;
        v_f8_st_tnsr((int5){0, dj + 0, bi, 0, 0}, s_K, k0);
        v_f8_st_tnsr((int5){0, dj + 1, bi, 0, 0}, s_K, k1);
        v_f8_st_tnsr((int5){0, dj + 2, bi, 0, 0}, s_K, k2);
        v_f8_st_tnsr((int5){0, dj + 3, bi, 0, 0}, s_K, k3);
        v_bf16_st_tnsr((int5){  0, dj + 0, bi, 0, 0}, s_V, v0.v1);
        v_bf16_st_tnsr((int5){128, dj + 0, bi, 0, 0}, s_V, v0.v2);
        v_bf16_st_tnsr((int5){  0, dj + 1, bi, 0, 0}, s_V, v1.v1);
        v_bf16_st_tnsr((int5){128, dj + 1, bi, 0, 0}, s_V, v1.v2);
        v_bf16_st_tnsr((int5){  0, dj + 2, bi, 0, 0}, s_V, v2.v1);
        v_bf16_st_tnsr((int5){128, dj + 2, bi, 0, 0}, s_V, v2.v2);
        v_bf16_st_tnsr((int5){  0, dj + 3, bi, 0, 0}, s_V, v3.v1);
        v_bf16_st_tnsr((int5){128, dj + 3, bi, 0, 0}, s_V, v3.v2);
    }
    #pragma clang loop unroll(disable)
    for (int j = jb_valid_end; j < jb_hi; ++j) {
        const int d = j << 2;
        v_f8_st_tnsr((int5){0, d + 0, bi, 0, 0}, s_K, zf8);
        v_f8_st_tnsr((int5){0, d + 1, bi, 0, 0}, s_K, zf8);
        v_f8_st_tnsr((int5){0, d + 2, bi, 0, 0}, s_K, zf8);
        v_f8_st_tnsr((int5){0, d + 3, bi, 0, 0}, s_K, zf8);
        v_bf16_st_tnsr((int5){  0, d + 0, bi, 0, 0}, s_V, zbf);
        v_bf16_st_tnsr((int5){128, d + 0, bi, 0, 0}, s_V, zbf);
        v_bf16_st_tnsr((int5){  0, d + 1, bi, 0, 0}, s_V, zbf);
        v_bf16_st_tnsr((int5){128, d + 1, bi, 0, 0}, s_V, zbf);
        v_bf16_st_tnsr((int5){  0, d + 2, bi, 0, 0}, s_V, zbf);
        v_bf16_st_tnsr((int5){128, d + 2, bi, 0, 0}, s_V, zbf);
        v_bf16_st_tnsr((int5){  0, d + 3, bi, 0, 0}, s_V, zbf);
        v_bf16_st_tnsr((int5){128, d + 3, bi, 0, 0}, s_V, zbf);
    }
}

void main(tensor work_meta, tensor union_blks, tensor q_grp, tensor k_cache, tensor v_cache,
          tensor s_Q, tensor s_K, tensor s_V, tensor perm_idx,
          int w_idx, int K_blks, int M, int flags) {
    if (w_idx == 0 || (flags & 8)) {
        cache_invalidate(SW_D);
    }

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int kv_cap    = get_dim_size(k_cache, 1);
    const int blk_cap   = kv_cap >> 2;
    const int use_perm  = flags & 1;
    const int upcast_v  = (flags >> 1) & 1;
    const int split_kh  = (flags >> 2) & 1;
    // V10 G=128 load balance: 4-blk chunks when split_kh=1 (256/192 chunks across 24 TPCs vs 128/96!)
    const int blk_sh    = split_kh ? 2 : 3;
    const int c_per_bi  = K_blks >> blk_sh;
    const int q_per_jb  = (M > K_blks) ? 2 : 1;
    const int G         = M >> 3;
    const minifloat256 zf8 = (minifloat256)0;
    const bfloat128 zbf    = (bfloat128)0;

    int last_s = -1;
    int gid = 0, blk_start = 0, blk_cnt = 0, is_first = 0, sf_kh = 0;

    int ch = start[1];
    #pragma clang loop unroll(disable)
    while (ch < end[1]) {
        int bi, c_loc, ch_bi_hi;
        if (split_kh) {
            bi       = 0;
            c_loc    = ch;
            ch_bi_hi = c_per_bi;
        } else if (c_per_bi == 128) {
            bi       = ch >> 7;
            c_loc    = ch & 127;
            ch_bi_hi = (bi + 1) << 7;
        } else {
            bi    = 0;
            c_loc = ch;
            if (c_loc >= c_per_bi) { c_loc -= c_per_bi; ++bi; }
            if (c_loc >= c_per_bi) { c_loc -= c_per_bi; ++bi; }
            if (c_loc >= c_per_bi) { c_loc -= c_per_bi; ++bi; }
            ch_bi_hi = (bi + 1) * c_per_bi;
        }
        const int s     = split_kh ? 0 : (bi >> 1);
        const int ch_hi = (end[1] < ch_bi_hi) ? end[1] : ch_bi_hi;
        const int jb_lo = c_loc << blk_sh;
        const int jb_hi = jb_lo + ((ch_hi - ch) << blk_sh);

        if (s != last_s) {
            last_s = s;
            const int m0 = s << 2;
            gid       = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 0, w_idx, 0, 0, 0}, work_meta));
            blk_start = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 1, w_idx, 0, 0, 0}, work_meta));
            blk_cnt   = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 2, w_idx, 0, 0, 0}, work_meta));
            const int sf = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 3, w_idx, 0, 0, 0}, work_meta));
            is_first  = (sf & 5) != 0;
            sf_kh     = (sf >> 4) & 1;
        }
        const int kh = split_kh ? sf_kh : (bi & 1);

        const int jb_valid_end = (jb_hi <= blk_cnt) ? jb_hi : ((jb_lo < blk_cnt) ? blk_cnt : jb_lo);

        #pragma clang loop unroll(disable)
        for (int j = jb_lo; j < jb_valid_end; j += 16) {
            prefetch((__global__ void*)gen_addr((int5){blk_start + j, gid, 0, 0, 0}, union_blks));
        }

        if (is_first) {
            const int r_lo = jb_lo * q_per_jb;
            const int r_hi_raw = jb_hi * q_per_jb;
            const int r_hi = (r_hi_raw < M) ? r_hi_raw : M;
            if (r_lo < r_hi) {
                #pragma clang loop unroll(disable)
                for (int r = r_lo; r < r_hi; r += 4) {
                    const int tok_log = gid * G + (r >> 3);
                    const int tok_src = use_perm
                        ? s_i32_ld_g((__global__ int*)gen_addr((int5){tok_log, 0, 0, 0, 0}, perm_idx))
                        : tok_log;
                    const int q_row = (tok_src << 3) + (r & 7);
                    const minifloat256 f0 = v_f8_ld_tnsr_b((int5){0, q_row + 0, kh, 0, 0}, q_grp, SW_L0CS);
                    const minifloat256 f1 = v_f8_ld_tnsr_b((int5){0, q_row + 1, kh, 0, 0}, q_grp, SW_L0CS);
                    const minifloat256 f2 = v_f8_ld_tnsr_b((int5){0, q_row + 2, kh, 0, 0}, q_grp, SW_L0CS);
                    const minifloat256 f3 = v_f8_ld_tnsr_b((int5){0, q_row + 3, kh, 0, 0}, q_grp, SW_L0CS);
                    v_f8_st_tnsr((int5){0, r + 0, bi, 0, 0}, s_Q, f0);
                    v_f8_st_tnsr((int5){0, r + 1, bi, 0, 0}, s_Q, f1);
                    v_f8_st_tnsr((int5){0, r + 2, bi, 0, 0}, s_Q, f2);
                    v_f8_st_tnsr((int5){0, r + 3, bi, 0, 0}, s_Q, f3);
                }
            }
        }

        if (!upcast_v) {
            v9g_stream_kv_f8_fused(union_blks, k_cache, v_cache, s_K, s_V, blk_start, gid, blk_cap, kh, bi, jb_lo, jb_valid_end, jb_hi, zf8);
        } else {
            v9g_stream_kv_upcast_v(union_blks, k_cache, v_cache, s_K, s_V, blk_start, gid, blk_cap, kh, bi, jb_lo, jb_valid_end, jb_hi, zf8, zbf);
        }

        ch = ch_hi;
    }
}
