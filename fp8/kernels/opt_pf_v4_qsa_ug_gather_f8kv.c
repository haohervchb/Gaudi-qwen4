// SPDX-License-Identifier: Apache-2.0
// Prefill v4 Track B Direct-SCAL Gaudi2 TPC-C Kernel:
//   Lean Zero-Stall 2-Block Ping-Pong Direct FP8-KV Union-Gather (`opt_pf_v4_qsa_ug_gather_f8kv.o`).
//
// Features:
//   - Reads 1-byte Gaudi2-Safe FP8 HBM `q_grp`, `k_cache`, AND `v_cache` (EXACT 2.0x less HBM read BW for Q, K, V!).
//   - Writes FP8 SRAM `s_Q` & `s_K` via direct 256B copy, AND upcasts FP8 `v_cache` -> linear BF16 `s_V` via
//     2-instruction Gaudi2 hardware `ld_tnsr UNPCK_8_TO_16 unpack` + `convert.f8_143 all_lanes target_type=bf16`
//     (zero VPU shuffle cycles!) so Hyb UG (`FP8 QK^T + BF16 PV`) keeps full speed with ZERO FP8-PV softmax overhead!
//   - Optional `mode == 2`: writes FP8 SRAM `s_V` directly (for pure FP8-QK + FP8-PV mode).
//   - Supports `K_blks = 128, 256, 512, 1024` (K_t = 512..4096) and 2-bank `s_Q[0/1]` Paired UG (`(flags & 5) != 0`).
//   - Identical 8-tensor / 4-SRF ABI to `opt_pf_v4_qsa_ug_gather_f8.o`, < 12 KiB L1I-hot `.text`!
//
// Tensors (8, dim 0 fastest):
//   0 work_meta  I32  [B_grp*4, n_work]
//   1 union_blks I32  [U_max, n_groups]
//   2 q_grp      F8   [256, 8*T_chunk, 2]
//   3 k_cache    F8   [256, kv_cap, 2]
//   4 v_cache    F8   [256, kv_cap, 2]
//   5 s_Q        F8   [256, M, B_ug]
//   6 s_K        F8   [256, K_t, B_ug]
//   7 s_V        BF16 [256, K_t, B_ug]   (default / mode == 0 or 4; F8 [256, K_t, B_ug] iff mode == 2)
// Scalar SRFs (4):
//   S0 int w_idx
//   S1 int K_blks (128, 256, 512, or 1024)
//   S2 int M      (128 or 256)
//   S3 int mode   (0 or 4: FP8 Q/K + upcast BF16 V; 2: FP8 Q/K/V direct)
// Index space: dim 1 = ch in [0 .. B_ug * (K_blks / 8)) -> add_tpc(..., B_ug * (K_blks / 8), 24).
#pragma clang fp contract(off)

#include "direct_math.h"

static inline int ugfk_load_src(tensor union_blks, int blk_start, int j, int gid, int blk_cap) {
    const int b = s_i32_ld_g((__global__ int*)gen_addr((int5){blk_start + j, gid, 0, 0, 0}, union_blks));
    return ((unsigned int)b < (unsigned int)blk_cap) ? (b << 2) : 0;
}

static inline void ugfk_stream_f8_direct(tensor union_blks, tensor cache, tensor s_dst,
                                         int blk_start, int gid, int blk_cap, int kh, int bi,
                                         int jb_lo, int jb_valid_end, int jb_hi, minifloat256 zf8) {
    if (jb_lo < jb_valid_end) {
        const int s0 = ugfk_load_src(union_blks, blk_start, jb_lo, gid, blk_cap);
        minifloat256 a0 = v_f8_ld_tnsr_b((int5){0, s0 + 0, kh, 0, 0}, cache);
        minifloat256 a1 = v_f8_ld_tnsr_b((int5){0, s0 + 1, kh, 0, 0}, cache);
        minifloat256 a2 = v_f8_ld_tnsr_b((int5){0, s0 + 2, kh, 0, 0}, cache);
        minifloat256 a3 = v_f8_ld_tnsr_b((int5){0, s0 + 3, kh, 0, 0}, cache);
        const int j_lim = jb_valid_end - 1;
        #pragma clang loop unroll(disable)
        for (int j = jb_lo; j < j_lim; ++j) {
            const int sn = ugfk_load_src(union_blks, blk_start, j + 1, gid, blk_cap);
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

#define UGFK_LD_UPCAST1(SRC, KH, CACHE, P0, P1, P2, P3) do {                                                        \
    (P0) = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, (SRC) + 0, (KH), 0, 0}, (CACHE)), SW_LINEAR); \
    (P1) = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, (SRC) + 1, (KH), 0, 0}, (CACHE)), SW_LINEAR); \
    (P2) = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, (SRC) + 2, (KH), 0, 0}, (CACHE)), SW_LINEAR); \
    (P3) = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b((int5){0, (SRC) + 3, (KH), 0, 0}, (CACHE)), SW_LINEAR); \
} while (0)

#define UGFK_ST_BF16_1(DST, BI, SDST, P0, P1, P2, P3) do {        \
    v_bf16_st_tnsr((int5){  0, (DST) + 0, (BI), 0, 0}, (SDST), (P0).v1); \
    v_bf16_st_tnsr((int5){128, (DST) + 0, (BI), 0, 0}, (SDST), (P0).v2); \
    v_bf16_st_tnsr((int5){  0, (DST) + 1, (BI), 0, 0}, (SDST), (P1).v1); \
    v_bf16_st_tnsr((int5){128, (DST) + 1, (BI), 0, 0}, (SDST), (P1).v2); \
    v_bf16_st_tnsr((int5){  0, (DST) + 2, (BI), 0, 0}, (SDST), (P2).v1); \
    v_bf16_st_tnsr((int5){128, (DST) + 2, (BI), 0, 0}, (SDST), (P2).v2); \
    v_bf16_st_tnsr((int5){  0, (DST) + 3, (BI), 0, 0}, (SDST), (P3).v1); \
    v_bf16_st_tnsr((int5){128, (DST) + 3, (BI), 0, 0}, (SDST), (P3).v2); \
} while (0)

static inline void ugfk_stream_f8_to_bf16(tensor union_blks, tensor cache, tensor s_dst,
                                          int blk_start, int gid, int blk_cap, int kh, int bi,
                                          int jb_lo, int jb_valid_end, int jb_hi, bfloat128 zbf) {
    int j = jb_lo;
    if (jb_lo + 1 < jb_valid_end) {
        bfloat256 a0, a1, a2, a3;
        bfloat256 b0, b1, b2, b3;
        const int s0 = ugfk_load_src(union_blks, blk_start, j, gid, blk_cap);
        UGFK_LD_UPCAST1(s0, kh, cache, a0, a1, a2, a3);
        const int j_lim = jb_valid_end - 2;
        #pragma clang loop unroll(disable)
        for (; j < j_lim; j += 2) {
            const int s1 = ugfk_load_src(union_blks, blk_start, j + 1, gid, blk_cap);
            const int s2 = ugfk_load_src(union_blks, blk_start, j + 2, gid, blk_cap);
            UGFK_LD_UPCAST1(s1, kh, cache, b0, b1, b2, b3);
            UGFK_ST_BF16_1((j + 0) << 2, bi, s_dst, a0, a1, a2, a3);
            UGFK_LD_UPCAST1(s2, kh, cache, a0, a1, a2, a3);
            UGFK_ST_BF16_1((j + 1) << 2, bi, s_dst, b0, b1, b2, b3);
        }
        UGFK_ST_BF16_1(j << 2, bi, s_dst, a0, a1, a2, a3);
        ++j;
    }
    #pragma clang loop unroll(disable)
    for (; j < jb_valid_end; ++j) {
        bfloat256 a0, a1, a2, a3;
        const int sj = ugfk_load_src(union_blks, blk_start, j, gid, blk_cap);
        UGFK_LD_UPCAST1(sj, kh, cache, a0, a1, a2, a3);
        UGFK_ST_BF16_1(j << 2, bi, s_dst, a0, a1, a2, a3);
    }
    #pragma clang loop unroll(disable)
    for (j = jb_valid_end; j < jb_hi; ++j) {
        const int d = j << 2;
        v_bf16_st_tnsr((int5){  0, d + 0, bi, 0, 0}, s_dst, zbf);
        v_bf16_st_tnsr((int5){128, d + 0, bi, 0, 0}, s_dst, zbf);
        v_bf16_st_tnsr((int5){  0, d + 1, bi, 0, 0}, s_dst, zbf);
        v_bf16_st_tnsr((int5){128, d + 1, bi, 0, 0}, s_dst, zbf);
        v_bf16_st_tnsr((int5){  0, d + 2, bi, 0, 0}, s_dst, zbf);
        v_bf16_st_tnsr((int5){128, d + 2, bi, 0, 0}, s_dst, zbf);
        v_bf16_st_tnsr((int5){  0, d + 3, bi, 0, 0}, s_dst, zbf);
        v_bf16_st_tnsr((int5){128, d + 3, bi, 0, 0}, s_dst, zbf);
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
    const int v_f8_out = (mode == 2) ? 1 : 0;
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
            }
        }

        ugfk_stream_f8_direct(union_blks, k_cache, s_K, blk_start, gid, blk_cap, kh, bi, jb_lo, jb_valid_end, jb_hi, zf8);
        if (v_f8_out) {
            ugfk_stream_f8_direct(union_blks, v_cache, s_V, blk_start, gid, blk_cap, kh, bi, jb_lo, jb_valid_end, jb_hi, zf8);
        } else {
            ugfk_stream_f8_to_bf16(union_blks, v_cache, s_V, blk_start, gid, blk_cap, kh, bi, jb_lo, jb_valid_end, jb_hi, zbf);
        }

        ch = ch_hi;
    }
}
