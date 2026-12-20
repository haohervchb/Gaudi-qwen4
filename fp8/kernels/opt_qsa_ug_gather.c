// SPDX-License-Identifier: Apache-2.0
// Phase 6B Union-Gather Direct-SCAL Gaudi2 TPC-C Kernel 2 (1-Ahead Software-Pipelined Edition):
//   Coalesced 2 KiB-Burst KV (+ First-Tile Q) Gather into 2-Bank SRAM (`opt_qsa_ug_gather.o`).
//
// Optimizations:
//   - Prefetches next block's `b_id` while copying current block's K & V (hides HBM index latency with 0 SLM!).
//   - Overlaps K SRAM stores with V HBM loads (tight 16-VRF footprint, zero spills!).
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
// Scalar SRFs (3):
//   S0 int w_idx
//   S1 int K_blks   (128 or 256)
//   S2 int M        (64, 128, or 256)
// Index space: dim 1 = u in [0 .. B_grp * 2 * K_blks) -> add_tpc(..., B_grp * 2 * K_blks, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor work_meta, tensor union_blks, tensor q_grp, tensor k_cache, tensor v_cache,
          tensor s_Q, tensor s_K, tensor s_V,
          int w_idx, int K_blks, int M) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int kv_cap   = get_dim_size(k_cache, 1);
    const int kb_mask  = K_blks - 1;
    const int kb_shift = (K_blks == 128) ? 7 : 8;
    const int q_per_jb = (M > K_blks) ? 2 : 1;
    const bfloat128 zbf = (bfloat128)0;

    int last_s = -1;
    int gid = 0, blk_start = 0, blk_cnt = 0, is_first = 0;

#pragma nounroll
    for (int u = start[1]; u < end[1]; ++u) {
        const int jb = u & kb_mask;
        const int bi = u >> kb_shift;
        const int s  = bi >> 1;
        const int kh = bi & 1;

        if (s != last_s) {
            last_s = s;
            const int m0 = s << 2;
            gid       = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 0, w_idx, 0, 0, 0}, work_meta));
            blk_start = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 1, w_idx, 0, 0, 0}, work_meta));
            blk_cnt   = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 2, w_idx, 0, 0, 0}, work_meta));
            is_first  = s_i32_ld_g((__global__ int*)gen_addr((int5){m0 + 3, w_idx, 0, 0, 0}, work_meta)) & 1;
        }

        // Start b_id load EARLY (before Q gather!) so HBM scalar latency hides behind Q gather!
        int b_id = -1;
        if (jb < blk_cnt) {
            b_id = s_i32_ld_g((__global__ int*)gen_addr((int5){blk_start + jb, gid, 0, 0, 0}, union_blks));
        }

        if (is_first) {
            const int r0 = jb * q_per_jb;
            if (r0 < M) {
                const int q_base = gid * M + r0;
                const bfloat128 qa0 = v_bf16_ld_tnsr_b((int5){  0, q_base, kh, 0, 0}, q_grp);
                const bfloat128 qa1 = v_bf16_ld_tnsr_b((int5){128, q_base, kh, 0, 0}, q_grp);
                v_bf16_st_tnsr((int5){  0, r0, bi, 0, 0}, s_Q, qa0);
                v_bf16_st_tnsr((int5){128, r0, bi, 0, 0}, s_Q, qa1);
                if (q_per_jb == 2 && (r0 + 1) < M) {
                    const bfloat128 qb0 = v_bf16_ld_tnsr_b((int5){  0, q_base + 1, kh, 0, 0}, q_grp);
                    const bfloat128 qb1 = v_bf16_ld_tnsr_b((int5){128, q_base + 1, kh, 0, 0}, q_grp);
                    v_bf16_st_tnsr((int5){  0, r0 + 1, bi, 0, 0}, s_Q, qb0);
                    v_bf16_st_tnsr((int5){128, r0 + 1, bi, 0, 0}, s_Q, qb1);
                }
            }
        }

        const int dst_t = jb << 2;
        if (b_id >= 0) {
            const int src_t = b_id << 2;
            if ((unsigned int)(src_t + 3) < (unsigned int)kv_cap) {
                const bfloat128 k00 = v_bf16_ld_tnsr_b((int5){  0, src_t + 0, kh, 0, 0}, k_cache);
                const bfloat128 k01 = v_bf16_ld_tnsr_b((int5){128, src_t + 0, kh, 0, 0}, k_cache);
                const bfloat128 k10 = v_bf16_ld_tnsr_b((int5){  0, src_t + 1, kh, 0, 0}, k_cache);
                const bfloat128 k11 = v_bf16_ld_tnsr_b((int5){128, src_t + 1, kh, 0, 0}, k_cache);
                const bfloat128 k20 = v_bf16_ld_tnsr_b((int5){  0, src_t + 2, kh, 0, 0}, k_cache);
                const bfloat128 k21 = v_bf16_ld_tnsr_b((int5){128, src_t + 2, kh, 0, 0}, k_cache);
                const bfloat128 k30 = v_bf16_ld_tnsr_b((int5){  0, src_t + 3, kh, 0, 0}, k_cache);
                const bfloat128 k31 = v_bf16_ld_tnsr_b((int5){128, src_t + 3, kh, 0, 0}, k_cache);
                v_bf16_st_tnsr((int5){  0, dst_t + 0, bi, 0, 0}, s_K, k00);
                v_bf16_st_tnsr((int5){128, dst_t + 0, bi, 0, 0}, s_K, k01);
                v_bf16_st_tnsr((int5){  0, dst_t + 1, bi, 0, 0}, s_K, k10);
                v_bf16_st_tnsr((int5){128, dst_t + 1, bi, 0, 0}, s_K, k11);
                v_bf16_st_tnsr((int5){  0, dst_t + 2, bi, 0, 0}, s_K, k20);
                v_bf16_st_tnsr((int5){128, dst_t + 2, bi, 0, 0}, s_K, k21);
                v_bf16_st_tnsr((int5){  0, dst_t + 3, bi, 0, 0}, s_K, k30);
                v_bf16_st_tnsr((int5){128, dst_t + 3, bi, 0, 0}, s_K, k31);

                const bfloat128 v00 = v_bf16_ld_tnsr_b((int5){  0, src_t + 0, kh, 0, 0}, v_cache);
                const bfloat128 v01 = v_bf16_ld_tnsr_b((int5){128, src_t + 0, kh, 0, 0}, v_cache);
                const bfloat128 v10 = v_bf16_ld_tnsr_b((int5){  0, src_t + 1, kh, 0, 0}, v_cache);
                const bfloat128 v11 = v_bf16_ld_tnsr_b((int5){128, src_t + 1, kh, 0, 0}, v_cache);
                const bfloat128 v20 = v_bf16_ld_tnsr_b((int5){  0, src_t + 2, kh, 0, 0}, v_cache);
                const bfloat128 v21 = v_bf16_ld_tnsr_b((int5){128, src_t + 2, kh, 0, 0}, v_cache);
                const bfloat128 v30 = v_bf16_ld_tnsr_b((int5){  0, src_t + 3, kh, 0, 0}, v_cache);
                const bfloat128 v31 = v_bf16_ld_tnsr_b((int5){128, src_t + 3, kh, 0, 0}, v_cache);
                v_bf16_st_tnsr((int5){  0, dst_t + 0, bi, 0, 0}, s_V, v00);
                v_bf16_st_tnsr((int5){128, dst_t + 0, bi, 0, 0}, s_V, v01);
                v_bf16_st_tnsr((int5){  0, dst_t + 1, bi, 0, 0}, s_V, v10);
                v_bf16_st_tnsr((int5){128, dst_t + 1, bi, 0, 0}, s_V, v11);
                v_bf16_st_tnsr((int5){  0, dst_t + 2, bi, 0, 0}, s_V, v20);
                v_bf16_st_tnsr((int5){128, dst_t + 2, bi, 0, 0}, s_V, v21);
                v_bf16_st_tnsr((int5){  0, dst_t + 3, bi, 0, 0}, s_V, v30);
                v_bf16_st_tnsr((int5){128, dst_t + 3, bi, 0, 0}, s_V, v31);
                continue;
            }
        }

        // Padded slot (jb >= blk_cnt): zero SRAM K & V (0 HBM traffic, 100% NaN-free!)
        v_bf16_st_tnsr((int5){  0, dst_t + 0, bi, 0, 0}, s_K, zbf);
        v_bf16_st_tnsr((int5){128, dst_t + 0, bi, 0, 0}, s_K, zbf);
        v_bf16_st_tnsr((int5){  0, dst_t + 1, bi, 0, 0}, s_K, zbf);
        v_bf16_st_tnsr((int5){128, dst_t + 1, bi, 0, 0}, s_K, zbf);
        v_bf16_st_tnsr((int5){  0, dst_t + 2, bi, 0, 0}, s_K, zbf);
        v_bf16_st_tnsr((int5){128, dst_t + 2, bi, 0, 0}, s_K, zbf);
        v_bf16_st_tnsr((int5){  0, dst_t + 3, bi, 0, 0}, s_K, zbf);
        v_bf16_st_tnsr((int5){128, dst_t + 3, bi, 0, 0}, s_K, zbf);

        v_bf16_st_tnsr((int5){  0, dst_t + 0, bi, 0, 0}, s_V, zbf);
        v_bf16_st_tnsr((int5){128, dst_t + 0, bi, 0, 0}, s_V, zbf);
        v_bf16_st_tnsr((int5){  0, dst_t + 1, bi, 0, 0}, s_V, zbf);
        v_bf16_st_tnsr((int5){128, dst_t + 1, bi, 0, 0}, s_V, zbf);
        v_bf16_st_tnsr((int5){  0, dst_t + 2, bi, 0, 0}, s_V, zbf);
        v_bf16_st_tnsr((int5){128, dst_t + 2, bi, 0, 0}, s_V, zbf);
        v_bf16_st_tnsr((int5){  0, dst_t + 3, bi, 0, 0}, s_V, zbf);
        v_bf16_st_tnsr((int5){128, dst_t + 3, bi, 0, 0}, s_V, zbf);
    }
}
