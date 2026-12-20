// SPDX-License-Identifier: Apache-2.0
// Track 2 Decode V3 Kernel: 24-TPC Batched DFlash2 5-Tap Gather (`tap_u[0..4]` SRAM -> `d_ctx_in` HBM).
//
// Replaces up to 320-span `copy_batch_sync` (~100-176 us!) with ONE single 24-TPC launch (~6 us!).
//
// Tensors (7 <= 16 TPC limit, dim 0 fastest):
//   0..4  tap_u0..4   BF16 [2048, 64]
//   5     meta        I32  [4, 8]       ([0, bi] = lane_row_off, [1, bi] = n_accepted)
//   6     dst_ctx_in  BF16 [10240, 64]  (row = bi * ctx_stride + t, cols k*2048 .. (k+1)*2048-1)
// SRFs (2): S0 int B, S1 int ctx_stride
// Grid: dim 1 = item in [0 .. B * ctx_stride) on 24 TPCs.
#pragma clang fp contract(off)

#include "direct_math.h"

static inline void v3df_copy_2048(tensor src, int sr, tensor dst, int dr, int col_off) {
#pragma clang loop unroll(disable)
    for (int c = 0; c < 2048; c += 512) {
        const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c +   0, sr, 0, 0, 0}, src);
        const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){c + 128, sr, 0, 0, 0}, src);
        const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){c + 256, sr, 0, 0, 0}, src);
        const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){c + 384, sr, 0, 0, 0}, src);
        v_bf16_st_tnsr((int5){col_off + c +   0, dr, 0, 0, 0}, dst, v0);
        v_bf16_st_tnsr((int5){col_off + c + 128, dr, 0, 0, 0}, dst, v1);
        v_bf16_st_tnsr((int5){col_off + c + 256, dr, 0, 0, 0}, dst, v2);
        v_bf16_st_tnsr((int5){col_off + c + 384, dr, 0, 0, 0}, dst, v3);
    }
}

void main(tensor tap0, tensor tap1, tensor tap2, tensor tap3, tensor tap4,
          tensor meta, tensor dst_ctx_in, int B, int ctx_stride) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1] || ctx_stride <= 0) return;
    const int total = B * ctx_stride;

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        if (item >= total) break;
        const int bi = item / ctx_stride;
        const int t  = item - bi * ctx_stride;
        const int lane_off = s_i32_ld_g((__global__ int*)gen_addr((int5){0, bi, 0, 0, 0}, meta));
        const int n_acc    = s_i32_ld_g((__global__ int*)gen_addr((int5){1, bi, 0, 0, 0}, meta));
        if (t >= n_acc) continue;
        const int sr = lane_off + t;
        v3df_copy_2048(tap0, sr, dst_ctx_in, item,    0);
        v3df_copy_2048(tap1, sr, dst_ctx_in, item, 2048);
        v3df_copy_2048(tap2, sr, dst_ctx_in, item, 4096);
        v3df_copy_2048(tap3, sr, dst_ctx_in, item, 6144);
        v3df_copy_2048(tap4, sr, dst_ctx_in, item, 8192);
    }
}
