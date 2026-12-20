// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B-FP8 QSA Block-4 Sparse KV Gather (< 6 KiB L1I-resident, LUT-free).
//
// Gathers up to 512 compressed-4 blocks (2048 tokens) + open causal tail (0..3 tokens) from
// HBM `k_cache/v_cache BF16 [256, kv_cap, 2]` into contiguous SRAM/HBM `k_sel/v_sel BF16 [256, W_buf, 2, T_out]`
// (zero-padding slots `[sel_len .. W_buf)`, e.g. W_buf = 2176 for 1-shot MME FlashGQA `W2176`!).
//
// 100% race-free across all 24 TPCs with zero integer division:
//   - Grid size = `T_out * 2 * 512` = `T_out << 10`.
//   - `j = item & 511` (block slot 0..511), `kh = (item >> 9) & 1`, `to = item >> 10`.
//   - Each `j` exclusively owns dst token slots `[4*j .. 4*j+3]`; `j == 511` also owns `[2048 .. W_buf-1]`.
//
// Tensors (6 <= 16 TPC limit, dim 0 fastest):
//   0 k_cache   BF16 [256, kv_cap, 2]
//   1 v_cache   BF16 [256, kv_cap, 2]
//   2 blk_ids   I32  [512, T_in]
//   3 positions I32  [T_in]
//   4 k_sel     BF16 [256, W_buf, 2, T_out]   (W_buf >= 2051, e.g. 2176)
//   5 v_sel     BF16 [256, W_buf, 2, T_out]
// Scalar SRFs (1):
//   S0 int tok_offset  (first token index in blk_ids/positions; 0 for batched T_out=T_in, or t for T_out=1)
// Index space: dim 1 = item in [0 .. T_out * 1024) -> DirectPlan::add_tpc(isa, tensors, srfs, T_out * 1024, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor k_cache, tensor v_cache, tensor blk_ids, tensor positions, tensor k_sel, tensor v_sel,
          int tok_offset) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int W_buf = get_dim_size(k_sel, 1);
    const bfloat128 z_bf = (bfloat128)0;

    for (int item = start[1]; item < end[1]; ++item) {
        const int j  = item & 511;
        const int kh = (item >> 9) & 1;
        const int to = item >> 10;
        const int ts = tok_offset + to;

        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){ts, 0, 0, 0, 0}, positions));
        const int n_vis = (pos >= 0) ? ((pos + 1) >> 2) : 0;
        const int tail_cnt = (pos >= 0) ? ((pos + 1) & 3) : 0;
        const int dst0 = j << 2;

        const int blk = s_i32_ld_g((__global__ int*)gen_addr((int5){j, ts, 0, 0, 0}, blk_ids));
        if (blk >= 0) {
            // Fast 4-token contiguous block gather (2 KiB K + 2 KiB V burst!)
            const int src0 = blk << 2;
            const bfloat128 k0l = v_bf16_ld_tnsr_b((int5){  0, src0 + 0, kh, 0, 0}, k_cache);
            const bfloat128 k0h = v_bf16_ld_tnsr_b((int5){128, src0 + 0, kh, 0, 0}, k_cache);
            const bfloat128 k1l = v_bf16_ld_tnsr_b((int5){  0, src0 + 1, kh, 0, 0}, k_cache);
            const bfloat128 k1h = v_bf16_ld_tnsr_b((int5){128, src0 + 1, kh, 0, 0}, k_cache);
            const bfloat128 k2l = v_bf16_ld_tnsr_b((int5){  0, src0 + 2, kh, 0, 0}, k_cache);
            const bfloat128 k2h = v_bf16_ld_tnsr_b((int5){128, src0 + 2, kh, 0, 0}, k_cache);
            const bfloat128 k3l = v_bf16_ld_tnsr_b((int5){  0, src0 + 3, kh, 0, 0}, k_cache);
            const bfloat128 k3h = v_bf16_ld_tnsr_b((int5){128, src0 + 3, kh, 0, 0}, k_cache);
            v_bf16_st_tnsr((int5){  0, dst0 + 0, kh, to, 0}, k_sel, k0l);
            v_bf16_st_tnsr((int5){128, dst0 + 0, kh, to, 0}, k_sel, k0h);
            v_bf16_st_tnsr((int5){  0, dst0 + 1, kh, to, 0}, k_sel, k1l);
            v_bf16_st_tnsr((int5){128, dst0 + 1, kh, to, 0}, k_sel, k1h);
            v_bf16_st_tnsr((int5){  0, dst0 + 2, kh, to, 0}, k_sel, k2l);
            v_bf16_st_tnsr((int5){128, dst0 + 2, kh, to, 0}, k_sel, k2h);
            v_bf16_st_tnsr((int5){  0, dst0 + 3, kh, to, 0}, k_sel, k3l);
            v_bf16_st_tnsr((int5){128, dst0 + 3, kh, to, 0}, k_sel, k3h);

            const bfloat128 v0l = v_bf16_ld_tnsr_b((int5){  0, src0 + 0, kh, 0, 0}, v_cache);
            const bfloat128 v0h = v_bf16_ld_tnsr_b((int5){128, src0 + 0, kh, 0, 0}, v_cache);
            const bfloat128 v1l = v_bf16_ld_tnsr_b((int5){  0, src0 + 1, kh, 0, 0}, v_cache);
            const bfloat128 v1h = v_bf16_ld_tnsr_b((int5){128, src0 + 1, kh, 0, 0}, v_cache);
            const bfloat128 v2l = v_bf16_ld_tnsr_b((int5){  0, src0 + 2, kh, 0, 0}, v_cache);
            const bfloat128 v2h = v_bf16_ld_tnsr_b((int5){128, src0 + 2, kh, 0, 0}, v_cache);
            const bfloat128 v3l = v_bf16_ld_tnsr_b((int5){  0, src0 + 3, kh, 0, 0}, v_cache);
            const bfloat128 v3h = v_bf16_ld_tnsr_b((int5){128, src0 + 3, kh, 0, 0}, v_cache);
            v_bf16_st_tnsr((int5){  0, dst0 + 0, kh, to, 0}, v_sel, v0l);
            v_bf16_st_tnsr((int5){128, dst0 + 0, kh, to, 0}, v_sel, v0h);
            v_bf16_st_tnsr((int5){  0, dst0 + 1, kh, to, 0}, v_sel, v1l);
            v_bf16_st_tnsr((int5){128, dst0 + 1, kh, to, 0}, v_sel, v1h);
            v_bf16_st_tnsr((int5){  0, dst0 + 2, kh, to, 0}, v_sel, v2l);
            v_bf16_st_tnsr((int5){128, dst0 + 2, kh, to, 0}, v_sel, v2h);
            v_bf16_st_tnsr((int5){  0, dst0 + 3, kh, to, 0}, v_sel, v3l);
            v_bf16_st_tnsr((int5){128, dst0 + 3, kh, to, 0}, v_sel, v3h);
        } else if (j == n_vis && tail_cnt > 0) {
            // Dense regime open causal tail falls right inside block slot j == n_vis
            const int src0 = n_vis << 2;
            for (int u = 0; u < 4; ++u) {
                if (u < tail_cnt) {
                    v_bf16_st_tnsr((int5){  0, dst0 + u, kh, to, 0}, k_sel, v_bf16_ld_tnsr_b((int5){  0, src0 + u, kh, 0, 0}, k_cache));
                    v_bf16_st_tnsr((int5){128, dst0 + u, kh, to, 0}, k_sel, v_bf16_ld_tnsr_b((int5){128, src0 + u, kh, 0, 0}, k_cache));
                    v_bf16_st_tnsr((int5){  0, dst0 + u, kh, to, 0}, v_sel, v_bf16_ld_tnsr_b((int5){  0, src0 + u, kh, 0, 0}, v_cache));
                    v_bf16_st_tnsr((int5){128, dst0 + u, kh, to, 0}, v_sel, v_bf16_ld_tnsr_b((int5){128, src0 + u, kh, 0, 0}, v_cache));
                } else {
                    v_bf16_st_tnsr((int5){  0, dst0 + u, kh, to, 0}, k_sel, z_bf);
                    v_bf16_st_tnsr((int5){128, dst0 + u, kh, to, 0}, k_sel, z_bf);
                    v_bf16_st_tnsr((int5){  0, dst0 + u, kh, to, 0}, v_sel, z_bf);
                    v_bf16_st_tnsr((int5){128, dst0 + u, kh, to, 0}, v_sel, z_bf);
                }
            }
        } else {
            for (int u = 0; u < 4; ++u) {
                v_bf16_st_tnsr((int5){  0, dst0 + u, kh, to, 0}, k_sel, z_bf);
                v_bf16_st_tnsr((int5){128, dst0 + u, kh, to, 0}, k_sel, z_bf);
                v_bf16_st_tnsr((int5){  0, dst0 + u, kh, to, 0}, v_sel, z_bf);
                v_bf16_st_tnsr((int5){128, dst0 + u, kh, to, 0}, v_sel, z_bf);
            }
        }

        // Block slot j == 511 exclusively owns [2048 .. W_buf - 1] (sparse open tail + zero pad!)
        if (j == 511 && W_buf > 2048) {
            const int src_tail = n_vis << 2;
            const int copy_cnt = (n_vis >= 512) ? tail_cnt : 0;
#pragma nounroll
            for (int s = 2048; s < W_buf; ++s) {
                const int u = s - 2048;
                if (u < copy_cnt) {
                    v_bf16_st_tnsr((int5){  0, s, kh, to, 0}, k_sel, v_bf16_ld_tnsr_b((int5){  0, src_tail + u, kh, 0, 0}, k_cache));
                    v_bf16_st_tnsr((int5){128, s, kh, to, 0}, k_sel, v_bf16_ld_tnsr_b((int5){128, src_tail + u, kh, 0, 0}, k_cache));
                    v_bf16_st_tnsr((int5){  0, s, kh, to, 0}, v_sel, v_bf16_ld_tnsr_b((int5){  0, src_tail + u, kh, 0, 0}, v_cache));
                    v_bf16_st_tnsr((int5){128, s, kh, to, 0}, v_sel, v_bf16_ld_tnsr_b((int5){128, src_tail + u, kh, 0, 0}, v_cache));
                } else {
                    v_bf16_st_tnsr((int5){  0, s, kh, to, 0}, k_sel, z_bf);
                    v_bf16_st_tnsr((int5){128, s, kh, to, 0}, k_sel, z_bf);
                    v_bf16_st_tnsr((int5){  0, s, kh, to, 0}, v_sel, z_bf);
                    v_bf16_st_tnsr((int5){128, s, kh, to, 0}, v_sel, z_bf);
                }
            }
        }
    }
}
