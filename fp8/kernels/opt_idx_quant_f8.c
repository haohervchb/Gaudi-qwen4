// SPDX-License-Identifier: Apache-2.0
// Phase 6D Custom TPC Kernel: Ultra-Fast 24-TPC Per-Row Dynamic Gaudi2-Safe FP8 Quantization for D=128
// (`idx_q [128, 4*T]` and `comp_k [128, N_blk]`).
//
// Processes 64 rows per work-item (pairs of 128B rows packed into FULL 256B cache-line-aligned FP8 stores,
// and 64 per-row F32 scales packed into ONE FULL 256B F32 store — ZERO partial-store cache thrashing!).
//
// Tensors (3, dim 0 fastest):
//   0  x_bf16    BF16 [128, N]     input rows (N must be even; e.g. 4*T for idx_q or N_blk for comp_k)
//   1  x_f8_256  F8   [256, N/2]   output FP8 (exact same bytes as F8 [128, N], max=240.0, zero 0x80!)
//   2  scales    F32  [N]          per-row linear FP32 scale `max(amax, 1e-12f) / 240.0f`
// SRFs: none
// Index space: dim 1 = group g in [0 .. ceil(N / 64)) -> DirectPlan::add_tpc(..., (N + 63) / 64, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

static inline minifloat256 oiq_clear_neg0(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

void main(tensor x_bf16, tensor x_f8_256, tensor scales) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int N = get_dim_size(x_bf16, 1);
    const int64 lane_i = (int64)read_lane_id_4b_b();

    #pragma clang loop unroll(disable)
    for (int g = start[1]; g < end[1]; ++g) {
        const int r0 = g << 6;
        const int n_rem = N - r0;
        if (n_rem <= 0) continue;
        const int n_here = (n_rem >= 64) ? 64 : n_rem;
        const int n_pairs = n_here >> 1;

        float64 sc_vec = 0.0f;
        #pragma clang loop unroll(disable)
        for (int p = 0; p < n_pairs; ++p) {
            const int ra = r0 + (p << 1);
            const int rb = ra + 1;
            const bfloat128 ba = v_bf16_ld_tnsr_b((int5){0, ra, 0, 0, 0}, x_bf16);
            const bfloat128 bb = v_bf16_ld_tnsr_b((int5){0, rb, 0, 0, 0}, x_bf16);
            const float64_pair_t fa = v_convert_bf16_to_f32_all_b(ba);
            const float64_pair_t fb = v_convert_bf16_to_f32_all_b(bb);

            const float64 ama = dm_row_max(v_f32_max_b(v_f32_abs_b(fa.v1), v_f32_abs_b(fa.v2)));
            const float64 amb = dm_row_max(v_f32_max_b(v_f32_abs_b(fb.v1), v_f32_abs_b(fb.v2)));
            const float64_pair_t sca = dm_linear_scale(ama, 1.0e-12f);
            const float64_pair_t scb = dm_linear_scale(amb, 1.0e-12f);

            sc_vec = v_f32_sel_eq_i32_b(lane_i, (p << 1) + 0, sca.v1, sc_vec);
            sc_vec = v_f32_sel_eq_i32_b(lane_i, (p << 1) + 1, scb.v1, sc_vec);

            const minifloat256 q = oiq_clear_neg0(dm_f32_interleaved_to_f8_256(
                fa.v1 * sca.v2, fa.v2 * sca.v2, fb.v1 * scb.v2, fb.v2 * scb.v2));
            v_f8_st_tnsr((int5){0, (r0 >> 1) + p, 0, 0, 0}, x_f8_256, q);
        }

        if (n_here >= 64) {
            v_f32_st_tnsr((int5){r0, 0, 0, 0, 0}, scales, sc_vec);
        } else {
            v_f32_st_tnsr_partial((int5){r0, 0, 0, 0, 0}, scales, sc_vec, n_here - 1, 0);
        }
    }
}
