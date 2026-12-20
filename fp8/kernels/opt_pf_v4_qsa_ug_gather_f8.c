// SPDX-License-Identifier: Apache-2.0
// Prefill v4 Track B Direct-SCAL Gaudi2 TPC-C Kernel:
//   Zero-Stall 2-Block Ping-Pong Fused BF16->Gaudi2-Safe FP8 Union-Gather (`opt_pf_v4_qsa_ug_gather_f8.o`).
//
// Features:
//   - Reads BF16 HBM `q_grp`, `k_cache`, `v_cache` (ZERO KV cache format change!) and converts on-the-fly
//     via 4-way interleaved `DM_BF16_QUAD_TO_F8_256` + `0x80->0x00` scrub into SRAM FP8 `s_Q`, `s_K`, `s_V`!
//   - Supports `K_blks = 256` (K_t=1024), `512` (K_t=2048), AND `1024` (K_t=4096)!
//   - Supports 2-bank `s_Q[0/1]` Paired UG schedule (`(flags & 5) != 0`).
//   - Optional `mode == 1` (SRF S3): FP8 `s_Q`/`s_K` + BF16 `s_V` for Hybrid FP8-QK + BF16-PV A/B!
//   - Optional `mode == 2` (SRF S3): Direct FP8 KV Cache (`k_cache`/`v_cache` ALREADY FP8 in HBM -> 2x less HBM read!)
//
// Tensors (8, dim 0 fastest):
//   0 work_meta  I32  [B_grp*4, n_work]
//   1 union_blks I32  [U_max, n_groups]
//   2 q_grp      BF16 [256, 8*T_chunk, 2]  (or F8 when mode == 2)
//   3 k_cache    BF16 [256, kv_cap, 2]     (or F8 when mode == 2)
//   4 v_cache    BF16 [256, kv_cap, 2]     (or F8 when mode == 2)
//   5 s_Q        F8   [256, M, B_ug]
//   6 s_K        F8   [256, K_t, B_ug]
//   7 s_V        F8   [256, K_t, B_ug]     (or BF16 [256, K_t, B_ug] when mode == 1)
// Scalar SRFs (4):
//   S0 int w_idx
//   S1 int K_blks (256, 512, or 1024)
//   S2 int M      (128 or 256)
//   S3 int mode   (0: BF16 HBM -> FP8 SRAM; 1: BF16 HBM -> FP8 Q/K + BF16 V; 2: FP8 HBM -> FP8 SRAM direct!)
// Index space: dim 1 = ch in [0 .. B_ug * (K_blks / 8)) -> add_tpc(..., B_ug * (K_blks / 8), 24).
#pragma clang fp contract(off)

#include "direct_math.h"

static inline minifloat256 ugf8_clear_neg0(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

#define UGF8_LD1(SRC, KH, CACHE, X00, X01, X10, X11, X20, X21, X30, X31) do { \
    (X00) = v_bf16_ld_tnsr_b((int5){  0, (SRC) + 0, (KH), 0, 0}, (CACHE));    \
    (X01) = v_bf16_ld_tnsr_b((int5){128, (SRC) + 0, (KH), 0, 0}, (CACHE));    \
    (X10) = v_bf16_ld_tnsr_b((int5){  0, (SRC) + 1, (KH), 0, 0}, (CACHE));    \
    (X11) = v_bf16_ld_tnsr_b((int5){128, (SRC) + 1, (KH), 0, 0}, (CACHE));    \
    (X20) = v_bf16_ld_tnsr_b((int5){  0, (SRC) + 2, (KH), 0, 0}, (CACHE));    \
    (X21) = v_bf16_ld_tnsr_b((int5){128, (SRC) + 2, (KH), 0, 0}, (CACHE));    \
    (X30) = v_bf16_ld_tnsr_b((int5){  0, (SRC) + 3, (KH), 0, 0}, (CACHE));    \
    (X31) = v_bf16_ld_tnsr_b((int5){128, (SRC) + 3, (KH), 0, 0}, (CACHE));    \
} while (0)

#define UGF8_ST1_F8(DST, BI, SCACHE, X00, X01, X10, X11, X20, X21, X30, X31) do { \
    minifloat256 _f0, _f1, _f2, _f3;                                              \
    DM_BF16_QUAD_TO_F8_256((X00), (X01), (X10), (X11), _f0, _f1);                 \
    DM_BF16_QUAD_TO_F8_256((X20), (X21), (X30), (X31), _f2, _f3);                 \
    v_f8_st_tnsr((int5){0, (DST) + 0, (BI), 0, 0}, (SCACHE), ugf8_clear_neg0(_f0)); \
    v_f8_st_tnsr((int5){0, (DST) + 1, (BI), 0, 0}, (SCACHE), ugf8_clear_neg0(_f1)); \
    v_f8_st_tnsr((int5){0, (DST) + 2, (BI), 0, 0}, (SCACHE), ugf8_clear_neg0(_f2)); \
    v_f8_st_tnsr((int5){0, (DST) + 3, (BI), 0, 0}, (SCACHE), ugf8_clear_neg0(_f3)); \
} while (0)

#define UGF8_ST1_BF16(DST, BI, SCACHE, X00, X01, X10, X11, X20, X21, X30, X31) do { \
    v_bf16_st_tnsr((int5){  0, (DST) + 0, (BI), 0, 0}, (SCACHE), (X00));            \
    v_bf16_st_tnsr((int5){128, (DST) + 0, (BI), 0, 0}, (SCACHE), (X01));            \
    v_bf16_st_tnsr((int5){  0, (DST) + 1, (BI), 0, 0}, (SCACHE), (X10));            \
    v_bf16_st_tnsr((int5){128, (DST) + 1, (BI), 0, 0}, (SCACHE), (X11));            \
    v_bf16_st_tnsr((int5){  0, (DST) + 2, (BI), 0, 0}, (SCACHE), (X20));            \
    v_bf16_st_tnsr((int5){128, (DST) + 2, (BI), 0, 0}, (SCACHE), (X21));            \
    v_bf16_st_tnsr((int5){  0, (DST) + 3, (BI), 0, 0}, (SCACHE), (X30));            \
    v_bf16_st_tnsr((int5){128, (DST) + 3, (BI), 0, 0}, (SCACHE), (X31));            \
} while (0)

static inline int ugf8_load_src(tensor union_blks, int blk_start, int j, int gid, int blk_cap) {
    const int b = s_i32_ld_g((__global__ int*)gen_addr((int5){blk_start + j, gid, 0, 0, 0}, union_blks));
    return ((unsigned int)b < (unsigned int)blk_cap) ? (b << 2) : 0;
}

static inline void ugf8_stream_f8(tensor union_blks, tensor cache, tensor s_dst,
                                  int blk_start, int gid, int blk_cap, int kh, int bi,
                                  int jb_lo, int jb_valid_end, int jb_hi, minifloat256 zf8) {
    int j = jb_lo;
    if (jb_lo + 1 < jb_valid_end) {
        bfloat128 a00, a01, a10, a11, a20, a21, a30, a31;
        bfloat128 b00, b01, b10, b11, b20, b21, b30, b31;
        const int s0 = ugf8_load_src(union_blks, blk_start, j, gid, blk_cap);
        UGF8_LD1(s0, kh, cache, a00, a01, a10, a11, a20, a21, a30, a31);
        const int j_lim = jb_valid_end - 2;
        #pragma clang loop unroll(disable)
        for (; j < j_lim; j += 2) {
            const int s1 = ugf8_load_src(union_blks, blk_start, j + 1, gid, blk_cap);
            const int s2 = ugf8_load_src(union_blks, blk_start, j + 2, gid, blk_cap);
            UGF8_LD1(s1, kh, cache, b00, b01, b10, b11, b20, b21, b30, b31);
            UGF8_ST1_F8((j + 0) << 2, bi, s_dst, a00, a01, a10, a11, a20, a21, a30, a31);
            UGF8_LD1(s2, kh, cache, a00, a01, a10, a11, a20, a21, a30, a31);
            UGF8_ST1_F8((j + 1) << 2, bi, s_dst, b00, b01, b10, b11, b20, b21, b30, b31);
        }
        UGF8_ST1_F8(j << 2, bi, s_dst, a00, a01, a10, a11, a20, a21, a30, a31);
        ++j;
    }
    #pragma clang loop unroll(disable)
    for (; j < jb_valid_end; ++j) {
        bfloat128 a00, a01, a10, a11, a20, a21, a30, a31;
        const int sj = ugf8_load_src(union_blks, blk_start, j, gid, blk_cap);
        UGF8_LD1(sj, kh, cache, a00, a01, a10, a11, a20, a21, a30, a31);
        UGF8_ST1_F8(j << 2, bi, s_dst, a00, a01, a10, a11, a20, a21, a30, a31);
    }
    #pragma clang loop unroll(disable)
    for (j = jb_valid_end; j < jb_hi; ++j) {
        const int d = j << 2;
        v_f8_st_tnsr((int5){0, d + 0, bi, 0, 0}, s_dst, zf8);
        v_f8_st_tnsr((int5){0, d + 1, bi, 0, 0}, s_dst, zf8);
        v_f8_st_tnsr((int5){0, d + 2, bi, 0, 0}, s_dst, zf8);
        v_f8_st_tnsr((int5){0, d + 3, bi, 0, 0}, s_dst, zf8);
    }
}

static inline void ugf8_stream_bf16(tensor union_blks, tensor cache, tensor s_dst,
                                    int blk_start, int gid, int blk_cap, int kh, int bi,
                                    int jb_lo, int jb_valid_end, int jb_hi, bfloat128 zbf) {
    int j = jb_lo;
    if (jb_lo + 1 < jb_valid_end) {
        bfloat128 a00, a01, a10, a11, a20, a21, a30, a31;
        bfloat128 b00, b01, b10, b11, b20, b21, b30, b31;
        const int s0 = ugf8_load_src(union_blks, blk_start, j, gid, blk_cap);
        UGF8_LD1(s0, kh, cache, a00, a01, a10, a11, a20, a21, a30, a31);
        const int j_lim = jb_valid_end - 2;
        #pragma clang loop unroll(disable)
        for (; j < j_lim; j += 2) {
            const int s1 = ugf8_load_src(union_blks, blk_start, j + 1, gid, blk_cap);
            const int s2 = ugf8_load_src(union_blks, blk_start, j + 2, gid, blk_cap);
            UGF8_LD1(s1, kh, cache, b00, b01, b10, b11, b20, b21, b30, b31);
            UGF8_ST1_BF16((j + 0) << 2, bi, s_dst, a00, a01, a10, a11, a20, a21, a30, a31);
            UGF8_LD1(s2, kh, cache, a00, a01, a10, a11, a20, a21, a30, a31);
            UGF8_ST1_BF16((j + 1) << 2, bi, s_dst, b00, b01, b10, b11, b20, b21, b30, b31);
        }
        UGF8_ST1_BF16(j << 2, bi, s_dst, a00, a01, a10, a11, a20, a21, a30, a31);
        ++j;
    }
    #pragma clang loop unroll(disable)
    for (; j < jb_valid_end; ++j) {
        bfloat128 a00, a01, a10, a11, a20, a21, a30, a31;
        const int sj = ugf8_load_src(union_blks, blk_start, j, gid, blk_cap);
        UGF8_LD1(sj, kh, cache, a00, a01, a10, a11, a20, a21, a30, a31);
        UGF8_ST1_BF16(j << 2, bi, s_dst, a00, a01, a10, a11, a20, a21, a30, a31);
    }
    #pragma clang loop unroll(disable)
    for (j = jb_valid_end; j < jb_hi; ++j) {
        UGF8_ST1_BF16(j << 2, bi, s_dst, zbf, zbf, zbf, zbf, zbf, zbf, zbf, zbf);
    }
}

static inline void ugf8_stream_f8_direct(tensor union_blks, tensor cache, tensor s_dst,
                                         int blk_start, int gid, int blk_cap, int kh, int bi,
                                         int jb_lo, int jb_valid_end, int jb_hi, minifloat256 zf8) {
    if (jb_lo < jb_valid_end) {
        const int s0 = ugf8_load_src(union_blks, blk_start, jb_lo, gid, blk_cap);
        minifloat256 a0 = v_f8_ld_tnsr_b((int5){0, s0 + 0, kh, 0, 0}, cache);
        minifloat256 a1 = v_f8_ld_tnsr_b((int5){0, s0 + 1, kh, 0, 0}, cache);
        minifloat256 a2 = v_f8_ld_tnsr_b((int5){0, s0 + 2, kh, 0, 0}, cache);
        minifloat256 a3 = v_f8_ld_tnsr_b((int5){0, s0 + 3, kh, 0, 0}, cache);
        const int j_lim = jb_valid_end - 1;
        #pragma clang loop unroll(disable)
        for (int j = jb_lo; j < j_lim; ++j) {
            const int sn = ugf8_load_src(union_blks, blk_start, j + 1, gid, blk_cap);
            const minifloat256 b0 = v_f8_ld_tnsr_b((int5){0, sn + 0, kh, 0, 0}, cache);
            const minifloat256 b1 = v_f8_ld_tnsr_b((int5){0, sn + 1, kh, 0, 0}, cache);
            const minifloat256 b2 = v_f8_ld_tnsr_b((int5){0, sn + 2, kh, 0, 0}, cache);
            const minifloat256 b3 = v_f8_ld_tnsr_b((int5){0, sn + 3, kh, 0, 0}, cache);
            const int dj = j << 2;
            v_f8_st_tnsr((int5){0, dj + 0, bi, 0, 0}, s_dst, a0);
            v_f8_st_tnsr((int5){0, dj + 1, bi, 0, 0}, s_dst, a1);
            v_f8_st_tnsr((int5){0, dj + 2, bi, 0, 0}, s_dst, a2);
            v_f8_st_tnsr((int5){0, dj + 3, bi, 0, 0}, s_dst, a3);
            a0 = b0; a1 = b1; a2 = b2; a3 = b3;
        }
        const int dj = j_lim << 2;
        v_f8_st_tnsr((int5){0, dj + 0, bi, 0, 0}, s_dst, a0);
        v_f8_st_tnsr((int5){0, dj + 1, bi, 0, 0}, s_dst, a1);
        v_f8_st_tnsr((int5){0, dj + 2, bi, 0, 0}, s_dst, a2);
        v_f8_st_tnsr((int5){0, dj + 3, bi, 0, 0}, s_dst, a3);
    }
    #pragma clang loop unroll(disable)
    for (int j = jb_valid_end; j < jb_hi; ++j) {
        const int d = j << 2;
        v_f8_st_tnsr((int5){0, d + 0, bi, 0, 0}, s_dst, zf8);
        v_f8_st_tnsr((int5){0, d + 1, bi, 0, 0}, s_dst, zf8);
        v_f8_st_tnsr((int5){0, d + 2, bi, 0, 0}, s_dst, zf8);
        v_f8_st_tnsr((int5){0, d + 3, bi, 0, 0}, s_dst, zf8);
    }
}

void main(tensor work_meta, tensor union_blks, tensor q_grp, tensor k_cache, tensor v_cache,
          tensor s_Q, tensor s_K, tensor s_V,
          int w_idx, int K_blks, int M, int mode) {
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
    const int c_shift  = (c_per_bi == 16) ? 4 : ((c_per_bi == 32) ? 5 : ((c_per_bi == 64) ? 6 : 7));
    const int q_per_jb = (M > K_blks) ? 2 : 1;
    const int v_bf16   = mode & 1;
    const int src_f8   = (mode >> 1) & 1;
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
                const int q_base = gid * M;
                if (src_f8) {
                    #pragma clang loop unroll(disable)
                    for (int r = r_lo; r < r_hi; r += 4) {
                        const minifloat256 f0 = v_f8_ld_tnsr_b((int5){0, q_base + r + 0, kh, 0, 0}, q_grp);
                        const minifloat256 f1 = v_f8_ld_tnsr_b((int5){0, q_base + r + 1, kh, 0, 0}, q_grp);
                        const minifloat256 f2 = v_f8_ld_tnsr_b((int5){0, q_base + r + 2, kh, 0, 0}, q_grp);
                        const minifloat256 f3 = v_f8_ld_tnsr_b((int5){0, q_base + r + 3, kh, 0, 0}, q_grp);
                        v_f8_st_tnsr((int5){0, r + 0, bi, 0, 0}, s_Q, f0);
                        v_f8_st_tnsr((int5){0, r + 1, bi, 0, 0}, s_Q, f1);
                        v_f8_st_tnsr((int5){0, r + 2, bi, 0, 0}, s_Q, f2);
                        v_f8_st_tnsr((int5){0, r + 3, bi, 0, 0}, s_Q, f3);
                    }
                } else {
                    #pragma clang loop unroll(disable)
                    for (int r = r_lo; r < r_hi; r += 4) {
                        bfloat128 q00, q01, q10, q11, q20, q21, q30, q31;
                        UGF8_LD1(q_base + r, kh, q_grp, q00, q01, q10, q11, q20, q21, q30, q31);
                        UGF8_ST1_F8(r, bi, s_Q, q00, q01, q10, q11, q20, q21, q30, q31);
                    }
                }
            }
        }

        if (src_f8) {
            ugf8_stream_f8_direct(union_blks, k_cache, s_K, blk_start, gid, blk_cap, kh, bi, jb_lo, jb_valid_end, jb_hi, zf8);
        } else {
            ugf8_stream_f8(union_blks, k_cache, s_K, blk_start, gid, blk_cap, kh, bi, jb_lo, jb_valid_end, jb_hi, zf8);
        }
        if (v_bf16) {
            ugf8_stream_bf16(union_blks, v_cache, s_V, blk_start, gid, blk_cap, kh, bi, jb_lo, jb_valid_end, jb_hi, zbf);
        } else if (src_f8) {
            ugf8_stream_f8_direct(union_blks, v_cache, s_V, blk_start, gid, blk_cap, kh, bi, jb_lo, jb_valid_end, jb_hi, zf8);
        } else {
            ugf8_stream_f8(union_blks, v_cache, s_V, blk_start, gid, blk_cap, kh, bi, jb_lo, jb_valid_end, jb_hi, zf8);
        }

        ch = ch_hi;
    }
}
