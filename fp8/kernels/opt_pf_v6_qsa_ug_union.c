// SPDX-License-Identifier: Apache-2.0
// Prefill v6 Direct-SCAL Gaudi2 TPC-C Kernel:
//   8-Way Batched Zero-Stall On-Device `blk_ids[512, T_full]` -> `union_blks + local_mask + valid_lim + ucnt`
//   (`opt_pf_v6_qsa_ug_union.o` v2).
//
// Upgrades over v1 (25.7 ms/L -> < 2 ms/L):
//   1. 8-Way Batched Non-Stalling RMW (8 parallel loads -> 8 parallel stores; all 512 block IDs per token are
//      strictly unique!) + always-nonzero sentinel at `s_gmask[n_clr, cid]` for 100% branchless clamping!
//   2. First-token (`t == first_t`) zero-load fast path (gmask is guaranteed 0 on entry -> pure writes!).
//   3. Exact per-group `g_min_blk = min_t n_vis(t)` shrinks Pass 2 causal scan from ~2,048 blocks to <= 9 blocks!
//   4. 8-Way Batched Pass 3 (`union_blks -> local_mask` + sparse-clear `s_gmask`).
//
// Tensors (7, dim 0 fastest):
//   0 blk_ids    I32 [512, T_full]        Q8 indexer output block IDs
//   1 pos        I32 [T_full]             token KV positions (-1 = padded)
//   2 s_gmask    I32 [kMaskCap, 24]       per-core private scratch (HBM L1D-cached or SRAM; cleared in-kernel)
//   3 union_blks I32 [U_cap, n_groups]    output union block IDs
//   4 local_mask I32 [U_cap, n_groups]    output per-block G-bit token masks
//   5 valid_lim  I32 [G, n_groups]        output per-token valid token limits
//   6 ucnt_out   I32 [n_groups]           output union block counts (PCIe host-mapped)
// Scalar SRFs (5):
//   S0 int tok_off    (0, 2048, 4096, ...)
//   S1 int G          (4, 8, 16, or 32)
//   S2 int pos0_blk   (unused fallback; exact g_min_blk computed per group)
//   S3 int n_vis_max  (upper bound of visible block IDs + 4; clears [0..n_vis_max) in s_gmask)
//   S4 int real_len   (active tokens in this slice <= n_groups * G)
// Index space: dim 1 = cid in [0 .. 24) -> add_tpc(..., 24u, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ int v6u_nvis[32];    // 128 B SLM: cached per-token n_vis
__local__ int v6u_tcnt[32];    // 128 B SLM: cached per-token tail_cnt
__local__ int v6u_vlim[32];    // 128 B SLM: computed per-token valid_lim

static inline void v6u_clear_gmask(tensor s_gmask, int cid, int n_clr) {
    const int64 z = (int64)0;
    const int n_vec = (n_clr + 63) >> 6;
    #pragma clang loop unroll(disable)
    for (int v = 0; v < n_vec; ++v) {
        v_i32_st_tnsr((int5){v << 6, cid, 0, 0, 0}, s_gmask, z);
    }
}

#define V6U_EMIT_NEW(BVAL) do {                                                                 \
    if ((BVAL) < g_min_blk) {                                                                   \
        if (u_old < U_cap) {                                                                    \
            s_i32_st_g((__global__ int*)gen_addr((int5){u_old, g, 0, 0, 0}, union_blks), (BVAL)); \
            ++u_old;                                                                            \
        } else {                                                                                \
            overflow = 1;                                                                       \
        }                                                                                       \
    } else {                                                                                    \
        if ((BVAL) < min_tail) min_tail = (BVAL);                                               \
        if ((BVAL) > max_tail) max_tail = (BVAL);                                               \
    }                                                                                           \
} while (0)

void main(tensor blk_ids, tensor pos, tensor s_gmask,
          tensor union_blks, tensor local_mask, tensor valid_lim, tensor ucnt_out,
          int tok_off, int G, int pos0_blk, int n_vis_max, int real_len) {
    (void)pos0_blk;
    cache_invalidate(SW_D);

    const int cid = get_index_space_offset()[1];
    if (cid >= 24) return;

    const int mask_cap = get_dim_size(s_gmask, 0);
    const int U_cap    = get_dim_size(union_blks, 0);
    const int n_groups = get_dim_size(union_blks, 1);
    const int max_clr  = (mask_cap > 64) ? (mask_cap - 64) : (mask_cap - 1);
    const int n_clr    = (n_vis_max < max_clr) ? n_vis_max : max_clr;

    // 1. Clear [0 .. align64(n_clr)) once per core & arm always-nonzero sentinel at s_gmask[n_clr, cid]
    v6u_clear_gmask(s_gmask, cid, n_clr);
    s_u32_st_g((__global__ unsigned int*)gen_addr((int5){n_clr, cid, 0, 0, 0}, s_gmask), 0xffffffffu);

    #pragma clang loop unroll(disable)
    for (int g = cid; g < n_groups; g += 24) {
        int g_min_blk = n_clr;
        int first_t   = -1;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < G; ++t) {
            const int q_loc = g * G + t;
            int p = -1;
            if (q_loc < real_len) {
                p = s_i32_ld_g((__global__ int*)gen_addr((int5){tok_off + q_loc, 0, 0, 0, 0}, pos));
            }
            if (p >= 0) {
                const int nv = (p + 1) >> 2;
                const int tc = (p + 1) & 3;
                v6u_nvis[t] = nv;
                v6u_tcnt[t] = tc;
                if (nv < g_min_blk) g_min_blk = nv;
                if (first_t < 0) first_t = t;
            } else {
                v6u_nvis[t] = -1;
                v6u_tcnt[t] = 0;
            }
            v6u_vlim[t] = 0;
        }

        if (first_t < 0) {
            #pragma clang loop unroll(disable)
            for (int t = 0; t < G; ++t) {
                s_i32_st_g((__global__ int*)gen_addr((int5){t, g, 0, 0, 0}, valid_lim), 0);
            }
            s_i32_st_g((__global__ int*)gen_addr((int5){g, 0, 0, 0, 0}, ucnt_out), 0);
            continue;
        }

        int u_old    = 0;
        int min_tail = n_clr;
        int max_tail = -1;
        int overflow = 0;

        // ---- Pass 1: 8-Way Batched Zero-Stall Insertion ----
        #pragma clang loop unroll(disable)
        for (int t = first_t; t < G; ++t) {
            const int n_vis = v6u_nvis[t];
            if (n_vis < 0) continue;
            const int q = tok_off + g * G + t;
            const unsigned int bit = 1u << t;

            prefetch((__global__ void*)gen_addr((int5){ 0, q, 0, 0, 0}, blk_ids));
            prefetch((__global__ void*)gen_addr((int5){16, q, 0, 0, 0}, blk_ids));

            if (t == first_t && n_vis >= 512) {
                // Zero-load fast path: gmask is guaranteed 0 and all 512 blocks of token first_t are distinct!
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 512; k += 8) {
                    if ((k & 15) == 0 && k + 32 < 512) {
                        prefetch((__global__ void*)gen_addr((int5){k + 32, q, 0, 0, 0}, blk_ids));
                    }
                    const int b0 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 0, q, 0, 0, 0}, blk_ids));
                    const int b1 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 1, q, 0, 0, 0}, blk_ids));
                    const int b2 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 2, q, 0, 0, 0}, blk_ids));
                    const int b3 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 3, q, 0, 0, 0}, blk_ids));
                    const int b4 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 4, q, 0, 0, 0}, blk_ids));
                    const int b5 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 5, q, 0, 0, 0}, blk_ids));
                    const int b6 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 6, q, 0, 0, 0}, blk_ids));
                    const int b7 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 7, q, 0, 0, 0}, blk_ids));
                    const int a0 = ((unsigned int)b0 < (unsigned int)n_clr) ? b0 : n_clr;
                    const int a1 = ((unsigned int)b1 < (unsigned int)n_clr) ? b1 : n_clr;
                    const int a2 = ((unsigned int)b2 < (unsigned int)n_clr) ? b2 : n_clr;
                    const int a3 = ((unsigned int)b3 < (unsigned int)n_clr) ? b3 : n_clr;
                    const int a4 = ((unsigned int)b4 < (unsigned int)n_clr) ? b4 : n_clr;
                    const int a5 = ((unsigned int)b5 < (unsigned int)n_clr) ? b5 : n_clr;
                    const int a6 = ((unsigned int)b6 < (unsigned int)n_clr) ? b6 : n_clr;
                    const int a7 = ((unsigned int)b7 < (unsigned int)n_clr) ? b7 : n_clr;
                    s_u32_st_g((__global__ unsigned int*)gen_addr((int5){a0, cid, 0, 0, 0}, s_gmask), (a0 != n_clr) ? bit : 0xffffffffu);
                    s_u32_st_g((__global__ unsigned int*)gen_addr((int5){a1, cid, 0, 0, 0}, s_gmask), (a1 != n_clr) ? bit : 0xffffffffu);
                    s_u32_st_g((__global__ unsigned int*)gen_addr((int5){a2, cid, 0, 0, 0}, s_gmask), (a2 != n_clr) ? bit : 0xffffffffu);
                    s_u32_st_g((__global__ unsigned int*)gen_addr((int5){a3, cid, 0, 0, 0}, s_gmask), (a3 != n_clr) ? bit : 0xffffffffu);
                    s_u32_st_g((__global__ unsigned int*)gen_addr((int5){a4, cid, 0, 0, 0}, s_gmask), (a4 != n_clr) ? bit : 0xffffffffu);
                    s_u32_st_g((__global__ unsigned int*)gen_addr((int5){a5, cid, 0, 0, 0}, s_gmask), (a5 != n_clr) ? bit : 0xffffffffu);
                    s_u32_st_g((__global__ unsigned int*)gen_addr((int5){a6, cid, 0, 0, 0}, s_gmask), (a6 != n_clr) ? bit : 0xffffffffu);
                    s_u32_st_g((__global__ unsigned int*)gen_addr((int5){a7, cid, 0, 0, 0}, s_gmask), (a7 != n_clr) ? bit : 0xffffffffu);
                    if (a0 != n_clr) V6U_EMIT_NEW(b0);
                    if (a1 != n_clr) V6U_EMIT_NEW(b1);
                    if (a2 != n_clr) V6U_EMIT_NEW(b2);
                    if (a3 != n_clr) V6U_EMIT_NEW(b3);
                    if (a4 != n_clr) V6U_EMIT_NEW(b4);
                    if (a5 != n_clr) V6U_EMIT_NEW(b5);
                    if (a6 != n_clr) V6U_EMIT_NEW(b6);
                    if (a7 != n_clr) V6U_EMIT_NEW(b7);
                }
            } else {
                // 8-Way Batched Non-Stalling RMW: 8 parallel loads -> 8 parallel stores -> sparse zero-check!
                #pragma clang loop unroll(disable)
                for (int k = 0; k < 512; k += 8) {
                    if ((k & 15) == 0 && k + 32 < 512) {
                        prefetch((__global__ void*)gen_addr((int5){k + 32, q, 0, 0, 0}, blk_ids));
                    }
                    const int b0 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 0, q, 0, 0, 0}, blk_ids));
                    const int b1 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 1, q, 0, 0, 0}, blk_ids));
                    const int b2 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 2, q, 0, 0, 0}, blk_ids));
                    const int b3 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 3, q, 0, 0, 0}, blk_ids));
                    const int b4 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 4, q, 0, 0, 0}, blk_ids));
                    const int b5 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 5, q, 0, 0, 0}, blk_ids));
                    const int b6 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 6, q, 0, 0, 0}, blk_ids));
                    const int b7 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 7, q, 0, 0, 0}, blk_ids));
                    const int a0 = ((unsigned int)b0 < (unsigned int)n_clr) ? b0 : n_clr;
                    const int a1 = ((unsigned int)b1 < (unsigned int)n_clr) ? b1 : n_clr;
                    const int a2 = ((unsigned int)b2 < (unsigned int)n_clr) ? b2 : n_clr;
                    const int a3 = ((unsigned int)b3 < (unsigned int)n_clr) ? b3 : n_clr;
                    const int a4 = ((unsigned int)b4 < (unsigned int)n_clr) ? b4 : n_clr;
                    const int a5 = ((unsigned int)b5 < (unsigned int)n_clr) ? b5 : n_clr;
                    const int a6 = ((unsigned int)b6 < (unsigned int)n_clr) ? b6 : n_clr;
                    const int a7 = ((unsigned int)b7 < (unsigned int)n_clr) ? b7 : n_clr;

                    __global__ unsigned int* const mp0 = (__global__ unsigned int*)gen_addr((int5){a0, cid, 0, 0, 0}, s_gmask);
                    __global__ unsigned int* const mp1 = (__global__ unsigned int*)gen_addr((int5){a1, cid, 0, 0, 0}, s_gmask);
                    __global__ unsigned int* const mp2 = (__global__ unsigned int*)gen_addr((int5){a2, cid, 0, 0, 0}, s_gmask);
                    __global__ unsigned int* const mp3 = (__global__ unsigned int*)gen_addr((int5){a3, cid, 0, 0, 0}, s_gmask);
                    __global__ unsigned int* const mp4 = (__global__ unsigned int*)gen_addr((int5){a4, cid, 0, 0, 0}, s_gmask);
                    __global__ unsigned int* const mp5 = (__global__ unsigned int*)gen_addr((int5){a5, cid, 0, 0, 0}, s_gmask);
                    __global__ unsigned int* const mp6 = (__global__ unsigned int*)gen_addr((int5){a6, cid, 0, 0, 0}, s_gmask);
                    __global__ unsigned int* const mp7 = (__global__ unsigned int*)gen_addr((int5){a7, cid, 0, 0, 0}, s_gmask);

                    const unsigned int p0 = s_u32_ld_g(mp0);
                    const unsigned int p1 = s_u32_ld_g(mp1);
                    const unsigned int p2 = s_u32_ld_g(mp2);
                    const unsigned int p3 = s_u32_ld_g(mp3);
                    const unsigned int p4 = s_u32_ld_g(mp4);
                    const unsigned int p5 = s_u32_ld_g(mp5);
                    const unsigned int p6 = s_u32_ld_g(mp6);
                    const unsigned int p7 = s_u32_ld_g(mp7);

                    s_u32_st_g(mp0, p0 | bit);
                    s_u32_st_g(mp1, p1 | bit);
                    s_u32_st_g(mp2, p2 | bit);
                    s_u32_st_g(mp3, p3 | bit);
                    s_u32_st_g(mp4, p4 | bit);
                    s_u32_st_g(mp5, p5 | bit);
                    s_u32_st_g(mp6, p6 | bit);
                    s_u32_st_g(mp7, p7 | bit);

                    if (((p0 == 0u) | (p1 == 0u) | (p2 == 0u) | (p3 == 0u)) != 0) {
                        if (p0 == 0u) V6U_EMIT_NEW(b0);
                        if (p1 == 0u) V6U_EMIT_NEW(b1);
                        if (p2 == 0u) V6U_EMIT_NEW(b2);
                        if (p3 == 0u) V6U_EMIT_NEW(b3);
                    }
                    if (((p4 == 0u) | (p5 == 0u) | (p6 == 0u) | (p7 == 0u)) != 0) {
                        if (p4 == 0u) V6U_EMIT_NEW(b4);
                        if (p5 == 0u) V6U_EMIT_NEW(b5);
                        if (p6 == 0u) V6U_EMIT_NEW(b6);
                        if (p7 == 0u) V6U_EMIT_NEW(b7);
                    }
                }
            }

            const int tc = v6u_tcnt[t];
            if (tc > 0 && (unsigned int)n_vis < (unsigned int)n_clr) {
                __global__ unsigned int* const mp = (__global__ unsigned int*)gen_addr((int5){n_vis, cid, 0, 0, 0}, s_gmask);
                const unsigned int prev = s_u32_ld_g(mp);
                s_u32_st_g(mp, prev | bit);
                if (prev == 0u) {
                    if (n_vis < min_tail) min_tail = n_vis;
                    if (n_vis > max_tail) max_tail = n_vis;
                }
            }
        }

        // ---- Pass 2: Collect b >= g_min_blk in strict ascending order (<= 9 blocks!) ----
        int U = u_old;
        if (max_tail >= min_tail) {
            #pragma clang loop unroll(disable)
            for (int b = min_tail; b <= max_tail; ++b) {
                const unsigned int m = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){b, cid, 0, 0, 0}, s_gmask));
                if (m != 0u) {
                    if (U < U_cap) {
                        s_i32_st_g((__global__ int*)gen_addr((int5){U, g, 0, 0, 0}, union_blks), b);
                        #pragma clang loop unroll(disable)
                        for (int t = 0; t < G; ++t) {
                            if (v6u_tcnt[t] > 0 && v6u_nvis[t] == b) {
                                v6u_vlim[t] = (U << 2) + v6u_tcnt[t];
                            }
                        }
                        ++U;
                    } else {
                        overflow = 1;
                    }
                }
            }
        }

        // Store valid_lim[0..G-1, g]
        #pragma clang loop unroll(disable)
        for (int t = 0; t < G; ++t) {
            int vl = 0;
            if (v6u_nvis[t] >= 0) {
                vl = (v6u_tcnt[t] > 0) ? v6u_vlim[t] : (U << 2);
            }
            s_i32_st_g((__global__ int*)gen_addr((int5){t, g, 0, 0, 0}, valid_lim), vl);
        }

        if (overflow) {
            v6u_clear_gmask(s_gmask, cid, n_clr);
            s_u32_st_g((__global__ unsigned int*)gen_addr((int5){n_clr, cid, 0, 0, 0}, s_gmask), 0xffffffffu);
            s_i32_st_g((__global__ int*)gen_addr((int5){g, 0, 0, 0, 0}, ucnt_out), -1);
            continue;
        }

        // ---- Pass 3: 8-Way Batched Emit local_mask + Sparse-Clear s_gmask ----
        int i = 0;
        #pragma clang loop unroll(disable)
        for (; i + 8 <= U; i += 8) {
            const int b0 = s_i32_ld_g((__global__ int*)gen_addr((int5){i + 0, g, 0, 0, 0}, union_blks));
            const int b1 = s_i32_ld_g((__global__ int*)gen_addr((int5){i + 1, g, 0, 0, 0}, union_blks));
            const int b2 = s_i32_ld_g((__global__ int*)gen_addr((int5){i + 2, g, 0, 0, 0}, union_blks));
            const int b3 = s_i32_ld_g((__global__ int*)gen_addr((int5){i + 3, g, 0, 0, 0}, union_blks));
            const int b4 = s_i32_ld_g((__global__ int*)gen_addr((int5){i + 4, g, 0, 0, 0}, union_blks));
            const int b5 = s_i32_ld_g((__global__ int*)gen_addr((int5){i + 5, g, 0, 0, 0}, union_blks));
            const int b6 = s_i32_ld_g((__global__ int*)gen_addr((int5){i + 6, g, 0, 0, 0}, union_blks));
            const int b7 = s_i32_ld_g((__global__ int*)gen_addr((int5){i + 7, g, 0, 0, 0}, union_blks));
            __global__ unsigned int* const mp0 = (__global__ unsigned int*)gen_addr((int5){b0, cid, 0, 0, 0}, s_gmask);
            __global__ unsigned int* const mp1 = (__global__ unsigned int*)gen_addr((int5){b1, cid, 0, 0, 0}, s_gmask);
            __global__ unsigned int* const mp2 = (__global__ unsigned int*)gen_addr((int5){b2, cid, 0, 0, 0}, s_gmask);
            __global__ unsigned int* const mp3 = (__global__ unsigned int*)gen_addr((int5){b3, cid, 0, 0, 0}, s_gmask);
            __global__ unsigned int* const mp4 = (__global__ unsigned int*)gen_addr((int5){b4, cid, 0, 0, 0}, s_gmask);
            __global__ unsigned int* const mp5 = (__global__ unsigned int*)gen_addr((int5){b5, cid, 0, 0, 0}, s_gmask);
            __global__ unsigned int* const mp6 = (__global__ unsigned int*)gen_addr((int5){b6, cid, 0, 0, 0}, s_gmask);
            __global__ unsigned int* const mp7 = (__global__ unsigned int*)gen_addr((int5){b7, cid, 0, 0, 0}, s_gmask);
            const unsigned int m0 = s_u32_ld_g(mp0);
            const unsigned int m1 = s_u32_ld_g(mp1);
            const unsigned int m2 = s_u32_ld_g(mp2);
            const unsigned int m3 = s_u32_ld_g(mp3);
            const unsigned int m4 = s_u32_ld_g(mp4);
            const unsigned int m5 = s_u32_ld_g(mp5);
            const unsigned int m6 = s_u32_ld_g(mp6);
            const unsigned int m7 = s_u32_ld_g(mp7);
            s_u32_st_g(mp0, 0u);
            s_u32_st_g(mp1, 0u);
            s_u32_st_g(mp2, 0u);
            s_u32_st_g(mp3, 0u);
            s_u32_st_g(mp4, 0u);
            s_u32_st_g(mp5, 0u);
            s_u32_st_g(mp6, 0u);
            s_u32_st_g(mp7, 0u);
            s_u32_st_g((__global__ unsigned int*)gen_addr((int5){i + 0, g, 0, 0, 0}, local_mask), m0);
            s_u32_st_g((__global__ unsigned int*)gen_addr((int5){i + 1, g, 0, 0, 0}, local_mask), m1);
            s_u32_st_g((__global__ unsigned int*)gen_addr((int5){i + 2, g, 0, 0, 0}, local_mask), m2);
            s_u32_st_g((__global__ unsigned int*)gen_addr((int5){i + 3, g, 0, 0, 0}, local_mask), m3);
            s_u32_st_g((__global__ unsigned int*)gen_addr((int5){i + 4, g, 0, 0, 0}, local_mask), m4);
            s_u32_st_g((__global__ unsigned int*)gen_addr((int5){i + 5, g, 0, 0, 0}, local_mask), m5);
            s_u32_st_g((__global__ unsigned int*)gen_addr((int5){i + 6, g, 0, 0, 0}, local_mask), m6);
            s_u32_st_g((__global__ unsigned int*)gen_addr((int5){i + 7, g, 0, 0, 0}, local_mask), m7);
        }
        #pragma clang loop unroll(disable)
        for (; i < U; ++i) {
            const int b = s_i32_ld_g((__global__ int*)gen_addr((int5){i, g, 0, 0, 0}, union_blks));
            __global__ unsigned int* const mp = (__global__ unsigned int*)gen_addr((int5){b, cid, 0, 0, 0}, s_gmask);
            const unsigned int m = s_u32_ld_g(mp);
            s_u32_st_g(mp, 0u);
            s_u32_st_g((__global__ unsigned int*)gen_addr((int5){i, g, 0, 0, 0}, local_mask), m);
        }

        s_i32_st_g((__global__ int*)gen_addr((int5){g, 0, 0, 0, 0}, ucnt_out), U);
    }
}
