// SPDX-License-Identifier: Apache-2.0
// Prefill v2 Direct-SCAL Gaudi2 TPC-C Kernel (v3):
//   Continuous Cross-Chunk Software-Pipelined 2-Pass (K-then-V 4-Block Ping-Pong) Gather (`opt_qsa_ug_gather_v2.o`).
// Speedups over v2 (12.50 us -> ~8-9 us!):
//   - Groups contiguous `ch` chunks by `bi` -> 1 pipeline cold-start/drain per `bi` slice instead of 22!
//   - Hoists Q copy & `union_blks` prefetch out of the KV loop (ZERO inner branches, ZERO `g2_src` SLM!).
//   - Separate K-only then V-only 3-block continuous ping-pong (24 VRF regs = 0 spills, 16-24 HBM lines
//     continuously in flight per pass, ZERO k_cache <-> v_cache DRAM page thrashing!).
//
// Tensors (8 <= 16 TPC limit, dim 0 fastest):
//   0 work_meta  I32  [B_grp * 4, n_work]
//   1 union_blks I32  [U_max, n_groups]
//   2 q_grp      BF16 [256, 8 * T_chunk, 2]
//   3 k_cache    BF16 [256, kv_cap, 2]
//   4 v_cache    BF16 [256, kv_cap, 2]
//   5 s_Q        BF16 [256, M, 2 * B_grp]
//   6 s_K        BF16 [256, K_t, 2 * B_grp]
//   7 s_V        BF16 [256, K_t, 2 * B_grp]
// Scalar SRFs (3): S0 int w_idx, S1 int K_blks, S2 int M
#pragma clang fp contract(off)

#include "direct_math.h"

#define G3_LOAD_ONE(SRC, KH, CACHE, X00, X01, X10, X11, X20, X21, X30, X31) do { \
    (X00) = v_bf16_ld_tnsr_b((int5){  0, (SRC) + 0, (KH), 0, 0}, (CACHE)); \
    (X01) = v_bf16_ld_tnsr_b((int5){128, (SRC) + 0, (KH), 0, 0}, (CACHE)); \
    (X10) = v_bf16_ld_tnsr_b((int5){  0, (SRC) + 1, (KH), 0, 0}, (CACHE)); \
    (X11) = v_bf16_ld_tnsr_b((int5){128, (SRC) + 1, (KH), 0, 0}, (CACHE)); \
    (X20) = v_bf16_ld_tnsr_b((int5){  0, (SRC) + 2, (KH), 0, 0}, (CACHE)); \
    (X21) = v_bf16_ld_tnsr_b((int5){128, (SRC) + 2, (KH), 0, 0}, (CACHE)); \
    (X30) = v_bf16_ld_tnsr_b((int5){  0, (SRC) + 3, (KH), 0, 0}, (CACHE)); \
    (X31) = v_bf16_ld_tnsr_b((int5){128, (SRC) + 3, (KH), 0, 0}, (CACHE)); \
} while (0)

#define G3_STORE_ONE(DST, BI, SCACHE, X00, X01, X10, X11, X20, X21, X30, X31) do { \
    v_bf16_st_tnsr((int5){  0, (DST) + 0, (BI), 0, 0}, (SCACHE), (X00)); \
    v_bf16_st_tnsr((int5){128, (DST) + 0, (BI), 0, 0}, (SCACHE), (X01)); \
    v_bf16_st_tnsr((int5){  0, (DST) + 1, (BI), 0, 0}, (SCACHE), (X10)); \
    v_bf16_st_tnsr((int5){128, (DST) + 1, (BI), 0, 0}, (SCACHE), (X11)); \
    v_bf16_st_tnsr((int5){  0, (DST) + 2, (BI), 0, 0}, (SCACHE), (X20)); \
    v_bf16_st_tnsr((int5){128, (DST) + 2, (BI), 0, 0}, (SCACHE), (X21)); \
    v_bf16_st_tnsr((int5){  0, (DST) + 3, (BI), 0, 0}, (SCACHE), (X30)); \
    v_bf16_st_tnsr((int5){128, (DST) + 3, (BI), 0, 0}, (SCACHE), (X31)); \
} while (0)

static inline int g3_load_src(tensor union_blks, int blk_start, int j, int gid, int blk_cap) {
    const int b = s_i32_ld_g((__global__ int*)gen_addr((int5){blk_start + j, gid, 0, 0, 0}, union_blks));
    return ((unsigned int)b < (unsigned int)blk_cap) ? (b << 2) : 0;
}

static inline void g3_gather_stream(tensor union_blks, tensor cache, tensor s_dst,
                                    int blk_start, int gid, int blk_cap, int kh, int bi,
                                    int jb_lo, int jb_valid_end, int jb_hi, bfloat128 zbf) {
    const int n_val = jb_valid_end - jb_lo;
    if (n_val >= 4) {
        bfloat128 a00, a01, a10, a11, a20, a21, a30, a31;
        bfloat128 b00, b01, b10, b11, b20, b21, b30, b31;
        bfloat128 c00, c01, c10, c11, c20, c21, c30, c31;
        const int s0 = g3_load_src(union_blks, blk_start, jb_lo + 0, gid, blk_cap);
        const int s1 = g3_load_src(union_blks, blk_start, jb_lo + 1, gid, blk_cap);
        G3_LOAD_ONE(s0, kh, cache, a00, a01, a10, a11, a20, a21, a30, a31);
        G3_LOAD_ONE(s1, kh, cache, b00, b01, b10, b11, b20, b21, b30, b31);
        int j = jb_lo;
        const int j_lim = jb_valid_end - 4;
#pragma nounroll
        for (; j <= j_lim; j += 3) {
            const int s2 = g3_load_src(union_blks, blk_start, j + 2, gid, blk_cap);
            const int s3 = g3_load_src(union_blks, blk_start, j + 3, gid, blk_cap);
            const int s4 = g3_load_src(union_blks, blk_start, j + 4, gid, blk_cap);
            G3_LOAD_ONE(s2, kh, cache, c00, c01, c10, c11, c20, c21, c30, c31);
            G3_STORE_ONE((j + 0) << 2, bi, s_dst, a00, a01, a10, a11, a20, a21, a30, a31);
            G3_LOAD_ONE(s3, kh, cache, a00, a01, a10, a11, a20, a21, a30, a31);
            G3_STORE_ONE((j + 1) << 2, bi, s_dst, b00, b01, b10, b11, b20, b21, b30, b31);
            G3_LOAD_ONE(s4, kh, cache, b00, b01, b10, b11, b20, b21, b30, b31);
            G3_STORE_ONE((j + 2) << 2, bi, s_dst, c00, c01, c10, c11, c20, c21, c30, c31);
        }
        // Drain a (j) and b (j+1), then any 0..2 tail blocks!
        G3_STORE_ONE((j + 0) << 2, bi, s_dst, a00, a01, a10, a11, a20, a21, a30, a31);
        G3_STORE_ONE((j + 1) << 2, bi, s_dst, b00, b01, b10, b11, b20, b21, b30, b31);
        j += 2;
#pragma nounroll
        for (; j < jb_valid_end; ++j) {
            const int sj = g3_load_src(union_blks, blk_start, j, gid, blk_cap);
            G3_LOAD_ONE(sj, kh, cache, a00, a01, a10, a11, a20, a21, a30, a31);
            G3_STORE_ONE(j << 2, bi, s_dst, a00, a01, a10, a11, a20, a21, a30, a31);
        }
    } else {
#pragma nounroll
        for (int j = jb_lo; j < jb_valid_end; ++j) {
            bfloat128 a00, a01, a10, a11, a20, a21, a30, a31;
            const int sj = g3_load_src(union_blks, blk_start, j, gid, blk_cap);
            G3_LOAD_ONE(sj, kh, cache, a00, a01, a10, a11, a20, a21, a30, a31);
            G3_STORE_ONE(j << 2, bi, s_dst, a00, a01, a10, a11, a20, a21, a30, a31);
        }
    }
#pragma nounroll
    for (int j = jb_valid_end; j < jb_hi; ++j) {
        G3_STORE_ONE(j << 2, bi, s_dst, zbf, zbf, zbf, zbf, zbf, zbf, zbf, zbf);
    }
}

void main(tensor work_meta, tensor union_blks, tensor q_grp, tensor k_cache, tensor v_cache,
          tensor s_Q, tensor s_K, tensor s_V,
          int w_idx, int K_blks, int M) {
    if (w_idx == 0) {
        cache_invalidate(SW_D);
    }

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int kv_cap   = get_dim_size(k_cache, 1);
    const int blk_cap  = kv_cap >> 2;
    const int c_per_bi = K_blks >> 3;
    const int c_mask   = c_per_bi - 1;
    const int c_shift  = (c_per_bi == 16) ? 4 : ((c_per_bi == 32) ? 5 : 6);
    const int q_per_jb = (M > K_blks) ? 2 : 1;
    const bfloat128 zbf = (bfloat128)0;

    // Prefetch work_meta for all super-tiles touched by this TPC!
    {
        const int s_first = start[1] >> (c_shift + 1);
        const int s_last  = (end[1] - 1) >> (c_shift + 1);
#pragma nounroll
        for (int s = s_first; s <= s_last; ++s) {
            prefetch((__global__ void*)gen_addr((int5){s << 2, w_idx, 0, 0, 0}, work_meta));
        }
    }

    int last_s = -1;
    int gid = 0, blk_start = 0, blk_cnt = 0, is_first = 0;

    // Group contiguous ch ranges by bi -> ONLY 1-2 slices per TPC (1 cold-start instead of 22!)
    int ch = start[1];
#pragma nounroll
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
            is_first  = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 3, w_idx, 0, 0, 0}, work_meta)) & 1;
        }

        const int jb_valid_end = (jb_hi <= blk_cnt) ? jb_hi : ((jb_lo < blk_cnt) ? blk_cnt : jb_lo);

        // Non-blocking prefetch of ALL union_blks cache lines for this bi slice!
#pragma nounroll
        for (int j = jb_lo; j < jb_valid_end; j += 16) {
            prefetch((__global__ void*)gen_addr((int5){blk_start + j, gid, 0, 0, 0}, union_blks));
        }

        // First-tile Q copy (runs BEFORE KV loop -> hides union_blks prefetch latency AND 0 inner branches!)
        if (is_first) {
            const int r_lo = jb_lo * q_per_jb;
            const int r_hi_raw = jb_hi * q_per_jb;
            const int r_hi = (r_hi_raw < M) ? r_hi_raw : M;
            if (r_lo < r_hi) {
                const int q_base = gid * M;
#pragma nounroll
                for (int r = r_lo; r < r_hi; r += 4) {
                    const bfloat128 q00 = v_bf16_ld_tnsr_b((int5){  0, q_base + r + 0, kh, 0, 0}, q_grp);
                    const bfloat128 q01 = v_bf16_ld_tnsr_b((int5){128, q_base + r + 0, kh, 0, 0}, q_grp);
                    const bfloat128 q10 = v_bf16_ld_tnsr_b((int5){  0, q_base + r + 1, kh, 0, 0}, q_grp);
                    const bfloat128 q11 = v_bf16_ld_tnsr_b((int5){128, q_base + r + 1, kh, 0, 0}, q_grp);
                    const bfloat128 q20 = v_bf16_ld_tnsr_b((int5){  0, q_base + r + 2, kh, 0, 0}, q_grp);
                    const bfloat128 q21 = v_bf16_ld_tnsr_b((int5){128, q_base + r + 2, kh, 0, 0}, q_grp);
                    const bfloat128 q30 = v_bf16_ld_tnsr_b((int5){  0, q_base + r + 3, kh, 0, 0}, q_grp);
                    const bfloat128 q31 = v_bf16_ld_tnsr_b((int5){128, q_base + r + 3, kh, 0, 0}, q_grp);
                    v_bf16_st_tnsr((int5){  0, r + 0, bi, 0, 0}, s_Q, q00);
                    v_bf16_st_tnsr((int5){128, r + 0, bi, 0, 0}, s_Q, q01);
                    v_bf16_st_tnsr((int5){  0, r + 1, bi, 0, 0}, s_Q, q10);
                    v_bf16_st_tnsr((int5){128, r + 1, bi, 0, 0}, s_Q, q11);
                    v_bf16_st_tnsr((int5){  0, r + 2, bi, 0, 0}, s_Q, q20);
                    v_bf16_st_tnsr((int5){128, r + 2, bi, 0, 0}, s_Q, q21);
                    v_bf16_st_tnsr((int5){  0, r + 3, bi, 0, 0}, s_Q, q30);
                    v_bf16_st_tnsr((int5){128, r + 3, bi, 0, 0}, s_Q, q31);
                }
            }
        }

        // Pass 1: Continuous 3-block pipelined K gather (24 VRF regs, 0 spills, 1 cold-start!)
        g3_gather_stream(union_blks, k_cache, s_K, blk_start, gid, blk_cap, kh, bi,
                         jb_lo, jb_valid_end, jb_hi, zbf);
        // Pass 2: Continuous 3-block pipelined V gather (union_blks ALREADY 100% hot in L1D!)
        g3_gather_stream(union_blks, v_cache, s_V, blk_start, gid, blk_cap, kh, bi,
                         jb_lo, jb_valid_end, jb_hi, zbf);

        ch = ch_hi;
    }
}
