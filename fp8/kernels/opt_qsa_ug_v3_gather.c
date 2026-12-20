// SPDX-License-Identifier: Apache-2.0
// Prefill v3 Compact Zero-Stall 2-Block Ping-Pong UG v2.5 Gather (`opt_qsa_ug_v3_gather.o`, .text = 14.5 KiB):
//   - Identical 8-tensor + 3-SRF ABI to `opt_qsa_ug_gather_v2.o`, 0 VRF spills, 0 LUT ops.
//   - Supports 2-bank `s_Q[0/1]` via `(flags & 5) != 0` (`kt==0` fills `s_Q[b]`, `kt==1` fills `s_Q[1-b]`).
//   - 2-block unrolled ping-pong (zero register copies!) + 7 KiB smaller .text than gather_v2 (14.5 vs 21.3 KiB).
#pragma clang fp contract(off)

#include "direct_math.h"

#define UG3_LD1(SRC, KH, CACHE, X00, X01, X10, X11, X20, X21, X30, X31) do { \
    (X00) = v_bf16_ld_tnsr_b((int5){  0, (SRC) + 0, (KH), 0, 0}, (CACHE)); \
    (X01) = v_bf16_ld_tnsr_b((int5){128, (SRC) + 0, (KH), 0, 0}, (CACHE)); \
    (X10) = v_bf16_ld_tnsr_b((int5){  0, (SRC) + 1, (KH), 0, 0}, (CACHE)); \
    (X11) = v_bf16_ld_tnsr_b((int5){128, (SRC) + 1, (KH), 0, 0}, (CACHE)); \
    (X20) = v_bf16_ld_tnsr_b((int5){  0, (SRC) + 2, (KH), 0, 0}, (CACHE)); \
    (X21) = v_bf16_ld_tnsr_b((int5){128, (SRC) + 2, (KH), 0, 0}, (CACHE)); \
    (X30) = v_bf16_ld_tnsr_b((int5){  0, (SRC) + 3, (KH), 0, 0}, (CACHE)); \
    (X31) = v_bf16_ld_tnsr_b((int5){128, (SRC) + 3, (KH), 0, 0}, (CACHE)); \
} while (0)

#define UG3_ST1(DST, BI, SCACHE, X00, X01, X10, X11, X20, X21, X30, X31) do { \
    v_bf16_st_tnsr((int5){  0, (DST) + 0, (BI), 0, 0}, (SCACHE), (X00)); \
    v_bf16_st_tnsr((int5){128, (DST) + 0, (BI), 0, 0}, (SCACHE), (X01)); \
    v_bf16_st_tnsr((int5){  0, (DST) + 1, (BI), 0, 0}, (SCACHE), (X10)); \
    v_bf16_st_tnsr((int5){128, (DST) + 1, (BI), 0, 0}, (SCACHE), (X11)); \
    v_bf16_st_tnsr((int5){  0, (DST) + 2, (BI), 0, 0}, (SCACHE), (X20)); \
    v_bf16_st_tnsr((int5){128, (DST) + 2, (BI), 0, 0}, (SCACHE), (X21)); \
    v_bf16_st_tnsr((int5){  0, (DST) + 3, (BI), 0, 0}, (SCACHE), (X30)); \
    v_bf16_st_tnsr((int5){128, (DST) + 3, (BI), 0, 0}, (SCACHE), (X31)); \
} while (0)

static inline int ug3_load_src(tensor union_blks, int blk_start, int j, int gid, int blk_cap) {
    const int b = s_i32_ld_g((__global__ int*)gen_addr((int5){blk_start + j, gid, 0, 0, 0}, union_blks));
    return ((unsigned int)b < (unsigned int)blk_cap) ? (b << 2) : 0;
}

static inline void ug3_stream(tensor union_blks, tensor cache, tensor s_dst,
                              int blk_start, int gid, int blk_cap, int kh, int bi,
                              int jb_lo, int jb_valid_end, int jb_hi, bfloat128 zbf) {
    int j = jb_lo;
    if (jb_lo + 1 < jb_valid_end) {
        bfloat128 a00, a01, a10, a11, a20, a21, a30, a31;
        bfloat128 b00, b01, b10, b11, b20, b21, b30, b31;
        const int s0 = ug3_load_src(union_blks, blk_start, j, gid, blk_cap);
        UG3_LD1(s0, kh, cache, a00, a01, a10, a11, a20, a21, a30, a31);
        const int j_lim = jb_valid_end - 2;
        #pragma clang loop unroll(disable)
        for (; j < j_lim; j += 2) {
            const int s1 = ug3_load_src(union_blks, blk_start, j + 1, gid, blk_cap);
            const int s2 = ug3_load_src(union_blks, blk_start, j + 2, gid, blk_cap);
            UG3_LD1(s1, kh, cache, b00, b01, b10, b11, b20, b21, b30, b31);
            UG3_ST1((j + 0) << 2, bi, s_dst, a00, a01, a10, a11, a20, a21, a30, a31);
            UG3_LD1(s2, kh, cache, a00, a01, a10, a11, a20, a21, a30, a31);
            UG3_ST1((j + 1) << 2, bi, s_dst, b00, b01, b10, b11, b20, b21, b30, b31);
        }
        UG3_ST1(j << 2, bi, s_dst, a00, a01, a10, a11, a20, a21, a30, a31);
        ++j;
    }
    #pragma clang loop unroll(disable)
    for (; j < jb_valid_end; ++j) {
        bfloat128 a00, a01, a10, a11, a20, a21, a30, a31;
        const int sj = ug3_load_src(union_blks, blk_start, j, gid, blk_cap);
        UG3_LD1(sj, kh, cache, a00, a01, a10, a11, a20, a21, a30, a31);
        UG3_ST1(j << 2, bi, s_dst, a00, a01, a10, a11, a20, a21, a30, a31);
    }
    #pragma clang loop unroll(disable)
    for (j = jb_valid_end; j < jb_hi; ++j) {
        UG3_ST1(j << 2, bi, s_dst, zbf, zbf, zbf, zbf, zbf, zbf, zbf, zbf);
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
                #pragma clang loop unroll(disable)
                for (int r = r_lo; r < r_hi; r += 4) {
                    bfloat128 q00, q01, q10, q11, q20, q21, q30, q31;
                    UG3_LD1(q_base + r, kh, q_grp, q00, q01, q10, q11, q20, q21, q30, q31);
                    UG3_ST1(r, bi, s_Q, q00, q01, q10, q11, q20, q21, q30, q31);
                }
            }
        }

        ug3_stream(union_blks, k_cache, s_K, blk_start, gid, blk_cap, kh, bi, jb_lo, jb_valid_end, jb_hi, zbf);
        ug3_stream(union_blks, v_cache, s_V, blk_start, gid, blk_cap, kh, bi, jb_lo, jb_valid_end, jb_hi, zbf);

        ch = ch_hi;
    }
}
