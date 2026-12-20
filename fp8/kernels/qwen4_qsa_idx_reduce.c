// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B-FP8 QSA Indexer ReLU-MQA 4-Head Score Reduction (< 4 KiB L1I-resident, LUT-free).
//
// Given MME `qsa_idx_score` raw dot products `dots_in F32 [W_blk, 4, T]` for compressed blocks
// `[blk_start, blk_start + W_blk)`, computes:
//   scores_out[b, t] = (b < (pos[t] + 1) / 4) ? scale * sum_{h=0..3} max(dots_in[b - blk_start, h, t], 0.0f) : 0.0f
// where scale = 1 / sqrt(128).
//
// Tensors (3 <= 16 TPC limit, dim 0 fastest):
//   0 dots_in    F32 [W_blk, 4, T]   raw MME dots (W_blk in {512, 1024, 2048, 4096})
//   1 positions  I32 [T]             logical query positions
//   2 scores_out F32 [N_cap, T]      accumulated block scores across tiles
// Scalar SRFs (2):
//   S0 float scale     (1.0f / sqrt(128.0f))
//   S1 int   blk_start (starting compressed block index of this tile)
// Index space: dim 1 = item in [0 .. T * (W_blk / 64)) -> DirectPlan::add_tpc(isa, tensors, srfs, T * (W_blk / 64), 24).
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor dots_in, tensor positions, tensor scores_out, float scale, int blk_start) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int W_blk = get_dim_size(dots_in, 0);
    const int N_cap = get_dim_size(scores_out, 0);
    const int v_shift = (W_blk >= 4096) ? 6 : ((W_blk >= 2048) ? 5 : ((W_blk >= 1024) ? 4 : 3));
    const int v_mask = (1 << v_shift) - 1;

    const int64 lane_i = as_int64(read_lane_id_4b_b());
    const float64 z0 = 0.0f;

    for (int item = start[1]; item < end[1]; ++item) {
        const int t = item >> v_shift;
        const int v = item & v_mask;
        const int c_in = v << 6;
        const int b0 = blk_start + c_in;
        if (b0 >= N_cap) continue;

        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){t, 0, 0, 0, 0}, positions));
        const int n_vis = (pos >= 0) ? ((pos + 1) >> 2) : 0;

        float64 s = z0;
        if (b0 < n_vis) {
            const float64 d0 = v_f32_max_b(v_f32_ld_tnsr_b((int5){c_in, 0, t, 0, 0}, dots_in), z0);
            const float64 d1 = v_f32_max_b(v_f32_ld_tnsr_b((int5){c_in, 1, t, 0, 0}, dots_in), z0);
            const float64 d2 = v_f32_max_b(v_f32_ld_tnsr_b((int5){c_in, 2, t, 0, 0}, dots_in), z0);
            const float64 d3 = v_f32_max_b(v_f32_ld_tnsr_b((int5){c_in, 3, t, 0, 0}, dots_in), z0);
            s = ((d0 + d1) + (d2 + d3)) * scale;
            if (b0 + 64 > n_vis) {
                s = v_f32_sel_less_i32_b(lane_i + b0, n_vis, s, z0);
            }
        }

        const int left = N_cap - b0;
        if (left >= 64) {
            v_f32_st_tnsr((int5){b0, t, 0, 0, 0}, scores_out, s);
        } else {
            v_f32_st_tnsr_partial((int5){b0, t, 0, 0, 0}, scores_out, s, left - 1, 0);
        }
    }
}
