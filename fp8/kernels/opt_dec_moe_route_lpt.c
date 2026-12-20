// SPDX-License-Identifier: Apache-2.0
// Phase 6C Custom Fused Kernel: Ultra-Fast Vector-Write Stage-B LPT Chunk Builder for T = 2..64!
//
// Runs on 1 TPC core immediately after `opt_dec_moe_route_p1.c` (and concurrently with `sh_w2` MME!):
//   - Reads `topk_ids [8, T]` (1 cache line in SRAM; L1D already invalidated on launch by tpc_cmd=0xf)
//   - For T <= 8 (S <= 64): packs `chunks`, `src_rows`, `slot_rank` in vector registers (v_i32_sel_eq_i32_b)
//     and emits ONLY `2 + T` vector SRAM burst stores (`v_i32_st_tnsr_partial`) instead of 181 uncached `s_i32_st_g`!
//   - Drops T=5/8 LPT latency from 6.8/8.6 us -> ~2.0 us!!
//
// Tensors (4, dim 0 fastest):
//   0  topk_ids   I32 [8, T]
//   1  slot_rank  I32 [8, T]
//   2  src_rows   I32 [S]
//   3  chunks     I32 [S + 1]
// Index space: dim 1 = 1 -> DirectPlan::add_tpc(..., 1, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ int lpt_cnt[256];
__local__ int lpt_cur[256];
__local__ int lpt_act[256];
__local__ int lpt_rt[512];
__local__ int lpt_sng[512];

void main(tensor topk_ids, tensor slot_rank, tensor src_rows, tensor chunks) {
    if (get_index_space_offset()[1] != 0) return;
    const int T = get_dim_size(topk_ids, 1);

#pragma clang loop unroll(disable)
    for (int e = 0; e < 256; e += 4) {
        lpt_cnt[e + 0] = 0; lpt_cnt[e + 1] = 0;
        lpt_cnt[e + 2] = 0; lpt_cnt[e + 3] = 0;
    }

    int n_act = 0;
#pragma clang loop unroll(disable)
    for (int r = 0; r < T; ++r) {
        const int br = r << 3;
#pragma clang loop unroll(disable)
        for (int k = 0; k < 8; ++k) {
            const int eid = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, topk_ids));
            lpt_rt[br + k] = eid;
            const int prev = lpt_cnt[eid];
            if (prev == 0) lpt_act[n_act++] = eid;
            lpt_cnt[eid] = prev + 1;
        }
    }

    if (T <= 8) {
        const int64 lid = (int64)read_lane_id_4b_b();
        int64 ch_v0 = 0;
        int ch64 = 0;
        int acc = 0, n_chunks = 0, n_sng = 0;
#pragma clang loop unroll(disable)
        for (int i = 0; i < n_act; ++i) {
            const int e = lpt_act[i];
            lpt_cur[e] = acc;
            const int cnt = lpt_cnt[e];
            int pos = acc, rem = cnt;
#pragma clang loop unroll(disable)
            while (rem >= 2) {
                const int val = (2 << 24) | (pos << 8) | e;
                ch_v0 = v_i32_sel_eq_i32_b(lid, 1 + n_chunks, val, ch_v0);
                ++n_chunks; pos += 2; rem -= 2;
            }
            if (rem == 1) lpt_sng[n_sng++] = (1 << 24) | (pos << 8) | e;
            acc += cnt;
        }
#pragma clang loop unroll(disable)
        for (int i = 0; i < n_sng; ++i) {
            const int idx = 1 + n_chunks;
            const int val = lpt_sng[i];
            if (idx < 64) ch_v0 = v_i32_sel_eq_i32_b(lid, idx, val, ch_v0);
            else ch64 = val;
            ++n_chunks;
        }
        ch_v0 = v_i32_sel_eq_i32_b(lid, 0, n_chunks, ch_v0);
        const int n_lo = (n_chunks < 64) ? n_chunks : 63;
        v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, chunks, ch_v0, n_lo, 0);
        if (n_chunks == 64) {
            v_i32_st_tnsr_partial((int5){64, 0, 0, 0, 0}, chunks, (int64)ch64, 0, 0);
        }

        int64 sr_v = 0;
#pragma clang loop unroll(disable)
        for (int r = 0; r < T; ++r) {
            const int br = r << 3;
            int64 rk_v = 0;
#pragma clang loop unroll(disable)
            for (int k = 0; k < 8; ++k) {
                const int e = lpt_rt[br + k];
                const int sl = lpt_cur[e]++;
                sr_v = v_i32_sel_eq_i32_b(lid, sl, r, sr_v);
                rk_v = v_i32_sel_eq_i32_b(lid, k, sl, rk_v);
            }
            v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, slot_rank, rk_v, 7, 0);
        }
        v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, src_rows, sr_v, (T << 3) - 1, 0);
        return;
    }

    int acc = 0, n_chunks = 0, n_sng = 0;
#pragma clang loop unroll(disable)
    for (int i = 0; i < n_act; ++i) {
        const int e = lpt_act[i];
        lpt_cur[e] = acc;
        const int cnt = lpt_cnt[e];
        int pos = acc, rem = cnt;
#pragma clang loop unroll(disable)
        while (rem >= 2) {
            s_i32_st_g((__global__ int*)gen_addr((int5){1 + n_chunks, 0, 0, 0, 0}, chunks),
                       (2 << 24) | (pos << 8) | e);
            ++n_chunks; pos += 2; rem -= 2;
        }
        if (rem == 1) lpt_sng[n_sng++] = (1 << 24) | (pos << 8) | e;
        acc += cnt;
    }
#pragma clang loop unroll(disable)
    for (int i = 0; i < n_sng; ++i) {
        s_i32_st_g((__global__ int*)gen_addr((int5){1 + n_chunks, 0, 0, 0, 0}, chunks), lpt_sng[i]);
        ++n_chunks;
    }
    s_i32_st_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, chunks), n_chunks);

#pragma clang loop unroll(disable)
    for (int r = 0; r < T; ++r) {
        const int br = r << 3;
#pragma clang loop unroll(disable)
        for (int k = 0; k < 8; ++k) {
            const int e = lpt_rt[br + k];
            const int sl = lpt_cur[e]++;
            s_i32_st_g((__global__ int*)gen_addr((int5){sl, 0, 0, 0, 0}, src_rows), r);
            s_i32_st_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, slot_rank), sl);
        }
    }
}
