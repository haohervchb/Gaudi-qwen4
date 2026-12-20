// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   On-Device 24-TPC DFlash2 Tap Interleaver (`opt_df_tap_pack.o`).
//
// Packs 5 separate target tap tensors `tap0..tap4 BF16 [2048, T_chunk]` starting at row `local_start`
// for `tail_n` tokens directly into contiguous `dst_cat BF16 [10240, max_rows]` (e.g. `dflash2_->d_ctx_in_addr()`),
// eliminating 40–80 MiB D2H + CPU transpose + H2D (`51–99 ms -> < 0.05 ms`!).
//
// Tensors (6 <= 16 TPC limit, dim 0 fastest):
//   0 tap0     BF16 [2048, T_chunk]
//   1 tap1     BF16 [2048, T_chunk]
//   2 tap2     BF16 [2048, T_chunk]
//   3 tap3     BF16 [2048, T_chunk]
//   4 tap4     BF16 [2048, T_chunk]
//   5 dst_cat  BF16 [10240, max_rows]
// Scalar SRFs (2):
//   S0 int local_start   (starting token row inside tap0..tap4)
//   S1 int tail_n        (number of token rows to pack, >= 1)
// Index space: dim 1 = tid in [0 .. 24) -> add_tpc(..., 24, 24) (fixed grid, SRF-patchable for any tail_n!).
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor tap0, tensor tap1, tensor tap2, tensor tap3, tensor tap4, tensor dst_cat,
          int local_start, int tail_n) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1] || tail_n <= 0) return;

    const int n_tpc = get_index_space_size()[1] > 0 ? 24 : 24;
    const int tid   = start[1];

#pragma nounroll
    for (int r = tid; r < tail_n; r += n_tpc) {
        const int sr = local_start + r;
#pragma nounroll
        for (int c = 0; c < 2048; c += 512) {
            const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){c +   0, sr, 0, 0, 0}, tap0);
            const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){c + 128, sr, 0, 0, 0}, tap0);
            const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){c + 256, sr, 0, 0, 0}, tap0);
            const bfloat128 a3 = v_bf16_ld_tnsr_b((int5){c + 384, sr, 0, 0, 0}, tap0);
            v_bf16_st_tnsr((int5){   0 + c +   0, r, 0, 0, 0}, dst_cat, a0);
            v_bf16_st_tnsr((int5){   0 + c + 128, r, 0, 0, 0}, dst_cat, a1);
            v_bf16_st_tnsr((int5){   0 + c + 256, r, 0, 0, 0}, dst_cat, a2);
            v_bf16_st_tnsr((int5){   0 + c + 384, r, 0, 0, 0}, dst_cat, a3);

            const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c +   0, sr, 0, 0, 0}, tap1);
            const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c + 128, sr, 0, 0, 0}, tap1);
            const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){c + 256, sr, 0, 0, 0}, tap1);
            const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){c + 384, sr, 0, 0, 0}, tap1);
            v_bf16_st_tnsr((int5){2048 + c +   0, r, 0, 0, 0}, dst_cat, b0);
            v_bf16_st_tnsr((int5){2048 + c + 128, r, 0, 0, 0}, dst_cat, b1);
            v_bf16_st_tnsr((int5){2048 + c + 256, r, 0, 0, 0}, dst_cat, b2);
            v_bf16_st_tnsr((int5){2048 + c + 384, r, 0, 0, 0}, dst_cat, b3);

            const bfloat128 c0 = v_bf16_ld_tnsr_b((int5){c +   0, sr, 0, 0, 0}, tap2);
            const bfloat128 c1 = v_bf16_ld_tnsr_b((int5){c + 128, sr, 0, 0, 0}, tap2);
            const bfloat128 c2 = v_bf16_ld_tnsr_b((int5){c + 256, sr, 0, 0, 0}, tap2);
            const bfloat128 c3 = v_bf16_ld_tnsr_b((int5){c + 384, sr, 0, 0, 0}, tap2);
            v_bf16_st_tnsr((int5){4096 + c +   0, r, 0, 0, 0}, dst_cat, c0);
            v_bf16_st_tnsr((int5){4096 + c + 128, r, 0, 0, 0}, dst_cat, c1);
            v_bf16_st_tnsr((int5){4096 + c + 256, r, 0, 0, 0}, dst_cat, c2);
            v_bf16_st_tnsr((int5){4096 + c + 384, r, 0, 0, 0}, dst_cat, c3);

            const bfloat128 d0 = v_bf16_ld_tnsr_b((int5){c +   0, sr, 0, 0, 0}, tap3);
            const bfloat128 d1 = v_bf16_ld_tnsr_b((int5){c + 128, sr, 0, 0, 0}, tap3);
            const bfloat128 d2 = v_bf16_ld_tnsr_b((int5){c + 256, sr, 0, 0, 0}, tap3);
            const bfloat128 d3 = v_bf16_ld_tnsr_b((int5){c + 384, sr, 0, 0, 0}, tap3);
            v_bf16_st_tnsr((int5){6144 + c +   0, r, 0, 0, 0}, dst_cat, d0);
            v_bf16_st_tnsr((int5){6144 + c + 128, r, 0, 0, 0}, dst_cat, d1);
            v_bf16_st_tnsr((int5){6144 + c + 256, r, 0, 0, 0}, dst_cat, d2);
            v_bf16_st_tnsr((int5){6144 + c + 384, r, 0, 0, 0}, dst_cat, d3);

            const bfloat128 e0 = v_bf16_ld_tnsr_b((int5){c +   0, sr, 0, 0, 0}, tap4);
            const bfloat128 e1 = v_bf16_ld_tnsr_b((int5){c + 128, sr, 0, 0, 0}, tap4);
            const bfloat128 e2 = v_bf16_ld_tnsr_b((int5){c + 256, sr, 0, 0, 0}, tap4);
            const bfloat128 e3 = v_bf16_ld_tnsr_b((int5){c + 384, sr, 0, 0, 0}, tap4);
            v_bf16_st_tnsr((int5){8192 + c +   0, r, 0, 0, 0}, dst_cat, e0);
            v_bf16_st_tnsr((int5){8192 + c + 128, r, 0, 0, 0}, dst_cat, e1);
            v_bf16_st_tnsr((int5){8192 + c + 256, r, 0, 0, 0}, dst_cat, e2);
            v_bf16_st_tnsr((int5){8192 + c + 384, r, 0, 0, 0}, dst_cat, e3);
        }
    }
}
