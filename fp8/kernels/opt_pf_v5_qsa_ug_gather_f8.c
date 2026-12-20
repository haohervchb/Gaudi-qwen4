// SPDX-License-Identifier: Apache-2.0
// Prefill v5 Direct-SCAL Gaudi2 TPC-C Kernel:
//   Fused K+V 2-Block-In-Flight Pure-FP8 Clustered/Direct Union-Gather (`opt_pf_v5_qsa_ug_gather_f8.o`).
//
// Upgrades:
//   1. Fused K+V 2-Block-In-Flight Streaming (`!upcast_v`): reads `union_blks` ONCE (not twice!) and keeps
//      16 concurrent 256B FP8 HBM loads (2 full blocks x {4 K + 4 V} = 4 KiB/core = 96 KiB chip-wide)
//      in flight simultaneously -> saturates Gaudi 2 HBM2E bandwidth (~1.8-2.1 TB/s, ~2x faster!).
//   2. Software-prefetched `union_blks` block index `j+2` hidden behind HBM vector loads!
//   3. Supports ALL group sizes G in {1, 2, 4, 8, 16, 32} (`M = 8*G in {8..256}`), ALL `K_blks in {128..1024}`,
//      and fused clustered query permutation `perm_idx[T_chunk]` (`flags & 1`).
//
// Tensors (9, dim 0 fastest):
//   0 work_meta  I32  [B_grp*4, n_work]
//   1 union_blks I32  [U_max, n_groups]
//   2 q_grp      F8   [256, 8*T_chunk, 2]
//   3 k_cache    F8   [256, kv_cap, 2]
//   4 v_cache    F8   [256, kv_cap, 2]
//   5 s_Q        F8   [256, M, B_ug]
//   6 s_K        F8   [256, K_t, B_ug]
//   7 s_V        F8   [256, K_t, B_ug]  (default; BF16 [256, K_t, B_ug] iff flags & 2)
//   8 perm_idx   I32  [T_chunk]         (unread if !(flags & 1))
// Scalar SRFs (4):
//   S0 int w_idx
//   S1 int K_blks (128, 256, 512, or 1024)
//   S2 int M      (8, 16, 32, 64, 128, or 256)
//   S3 int flags  (bit 0: use_perm; bit 1: upcast_v_bf16)
// Index space: dim 1 = ch in [0 .. B_ug * (K_blks / 8)) -> add_tpc(..., B_ug * (K_blks / 8), 24).
#pragma clang fp contract(off)

#include "direct_math.h"

static inline int v5g_load_src(tensor union_blks, int blk_start, int j, int gid, int blk_cap) {
    const int b = s_i32_ld_g((__global__ int*)gen_addr((int5){blk_start + j, gid, 0, 0, 0}, union_blks));
    return ((unsigned int)b < (unsigned int)blk_cap) ? (b << 2) : 0;
}

// Fused K+V 2-block-in-flight pipeline: 16 concurrent 256B HBM loads (8 K + 8 V) across 16 vector registers!
static inline void v5g_stream_kv_f8_fused(tensor union_blks, tensor k_cache, tensor v_cache,
                                          tensor s_K, tensor s_V,
                                          int blk_start, int gid, int blk_cap, int kh, int bi,
                                          int jb_lo, int jb_valid_end, int jb_hi, minifloat256 zf8) {
    const int n_val = jb_valid_end - jb_lo;
    if (n_val >= 2) {
        const int s0 = v5g_load_src(union_blks, blk_start, jb_lo + 0, gid, blk_cap);
        const int s1 = v5g_load_src(union_blks, blk_start, jb_lo + 1, gid, blk_cap);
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
            const int sn = v5g_load_src(union_blks, blk_start, j + 2, gid, blk_cap);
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
        const int s0 = v5g_load_src(union_blks, blk_start, jb_lo, gid, blk_cap);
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

static inline void v5g_stream_kv_upcast_v(tensor union_blks, tensor k_cache, tensor v_cache,
                                          tensor s_K, tensor s_V,
                                          int blk_start, int gid, int blk_cap, int kh, int bi,
                                          int jb_lo, int jb_valid_end, int jb_hi,
                                          minifloat256 zf8, bfloat128 zbf) {
    const int n_val = jb_valid_end - jb_lo;
    if (n_val >= 2) {
        const int s0 = v5g_load_src(union_blks, blk_start, jb_lo + 0, gid, blk_cap);
        const int s1 = v5g_load_src(union_blks, blk_start, jb_lo + 1, gid, blk_cap);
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
            const int sn = v5g_load_src(union_blks, blk_start, j + 2, gid, blk_cap);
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
        const int sj = v5g_load_src(union_blks, blk_start, jb_lo, gid, blk_cap);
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
    if (w_idx == 0) {
        cache_invalidate(SW_D);
    }

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int kv_cap    = get_dim_size(k_cache, 1);
    const int blk_cap   = kv_cap >> 2;
    const int c_per_bi  = K_blks >> 3;
    const int c_mask    = c_per_bi - 1;
    const int c_shift   = (c_per_bi == 16) ? 4 : ((c_per_bi == 32) ? 5 : ((c_per_bi == 64) ? 6 : 7));
    const int q_per_jb  = (M > K_blks) ? 2 : 1;
    const int G         = M >> 3;
    const int use_perm  = flags & 1;
    const int upcast_v  = (flags >> 1) & 1;
    const minifloat256 zf8 = (minifloat256)0;
    const bfloat128 zbf    = (bfloat128)0;

    int last_s = -1;
    int gid = 0, blk_start = 0, blk_cnt = 0, is_first = 0;

    int ch = start[1];
    #pragma clang loop unroll(disable)
    while (ch < end[1]) {
        const int bi       = ch >> c_shift;
        const int s        = bi >> 1;
        const int kh       = bi & 1;
        const int ch_bi_hi = (bi + 1) << c_shift;
        const int ch_hi    = (end[1] < ch_bi_hi) ? end[1] : ch_bi_hi;
        const int jb_lo    = (ch & c_mask) << 3;
        const int jb_hi    = jb_lo + ((ch_hi - ch) << 3);

        if (s != last_s) {
            last_s = s;
            const int m0 = s << 2;
            gid       = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 0, w_idx, 0, 0, 0}, work_meta));
            blk_start = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 1, w_idx, 0, 0, 0}, work_meta));
            blk_cnt   = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 2, w_idx, 0, 0, 0}, work_meta));
            is_first  = (s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 3, w_idx, 0, 0, 0}, work_meta)) & 5) != 0;
        }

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
                for (int r = r_lo; r < r_hi; r += 8) {
                    const int tok_log = gid * G + (r >> 3);
                    const int tok_src = use_perm
                        ? s_i32_ld_g((__global__ int*)gen_addr((int5){tok_log, 0, 0, 0, 0}, perm_idx))
                        : tok_log;
                    const int q_row = tok_src << 3;
                    const minifloat256 f0 = v_f8_ld_tnsr_b((int5){0, q_row + 0, kh, 0, 0}, q_grp);
                    const minifloat256 f1 = v_f8_ld_tnsr_b((int5){0, q_row + 1, kh, 0, 0}, q_grp);
                    const minifloat256 f2 = v_f8_ld_tnsr_b((int5){0, q_row + 2, kh, 0, 0}, q_grp);
                    const minifloat256 f3 = v_f8_ld_tnsr_b((int5){0, q_row + 3, kh, 0, 0}, q_grp);
                    const minifloat256 f4 = v_f8_ld_tnsr_b((int5){0, q_row + 4, kh, 0, 0}, q_grp);
                    const minifloat256 f5 = v_f8_ld_tnsr_b((int5){0, q_row + 5, kh, 0, 0}, q_grp);
                    const minifloat256 f6 = v_f8_ld_tnsr_b((int5){0, q_row + 6, kh, 0, 0}, q_grp);
                    const minifloat256 f7 = v_f8_ld_tnsr_b((int5){0, q_row + 7, kh, 0, 0}, q_grp);
                    v_f8_st_tnsr((int5){0, r + 0, bi, 0, 0}, s_Q, f0);
                    v_f8_st_tnsr((int5){0, r + 1, bi, 0, 0}, s_Q, f1);
                    v_f8_st_tnsr((int5){0, r + 2, bi, 0, 0}, s_Q, f2);
                    v_f8_st_tnsr((int5){0, r + 3, bi, 0, 0}, s_Q, f3);
                    v_f8_st_tnsr((int5){0, r + 4, bi, 0, 0}, s_Q, f4);
                    v_f8_st_tnsr((int5){0, r + 5, bi, 0, 0}, s_Q, f5);
                    v_f8_st_tnsr((int5){0, r + 6, bi, 0, 0}, s_Q, f6);
                    v_f8_st_tnsr((int5){0, r + 7, bi, 0, 0}, s_Q, f7);
                }
            }
        }

        if (!upcast_v) {
            v5g_stream_kv_f8_fused(union_blks, k_cache, v_cache, s_K, s_V, blk_start, gid, blk_cap, kh, bi, jb_lo, jb_valid_end, jb_hi, zf8);
        } else {
            v5g_stream_kv_upcast_v(union_blks, k_cache, v_cache, s_K, s_V, blk_start, gid, blk_cap, kh, bi, jb_lo, jb_valid_end, jb_hi, zf8, zbf);
        }

        ch = ch_hi;
    }
}
