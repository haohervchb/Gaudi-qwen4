// SPDX-License-Identifier: Apache-2.0
// Phase 6D Wave-3 Custom TPC Kernel: Adaptive Row/Chunk 2-Tile-Unrolled Pure-BF16 ReLU-4H-Sum -> Compact U16 Scores
// (with Optional Exact Per-Head/Per-Block FP8 Descaling!).
//
// Wave-3 Upgrade:
//   - Prefill (`Bq >= 24`): 1 item/row (`Bq` items across 24 TPCs) -> loads `positions[r]` ONCE per row!
//   - Decode (`Bq < 24`): `chunks_per_row` items/row (`chunk_w = 256/512` blocks, 2-tile unrolled) -> keeps
//     all 24 TPCs 100% busy even at `T = 1` @ 128K!
//   - Caller passes `n_items = (Bq >= 24) ? Bq : Bq * min(32, max(1, W_blk / 256))`.
//
// Tensors (5, dim 0 fastest):
//   0  dots_bf16   BF16 [W_blk, 4, Bq]   raw MME BF16 dot products (W_blk % 128 == 0)
//   1  positions   I32  [Bq]             logical query positions
//   2  sq          F32  [4, Bq]          per-(head, q) FP8 scale (unread if !(flags & 1))
//   3  sk          F32  [W_blk]          per-block FP8 scale for this tile (unread if !(flags & 1))
//   4  scores_u16  BF16 [N_cap, Bq]      compact non-negative BF16 block scores (2B/block!)
// SRFs (3):
//   S0 float scale      (1.0f / sqrt(128.0f); used in FP8 mode)
//   S1 int   blk_start  (starting compressed block index of this tile)
//   S2 int   flags      (bit 0: apply_fp8_descale)
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor dots_bf16, tensor positions, tensor sq, tensor sk, tensor scores_u16,
          float scale, int blk_start, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int W_blk = get_dim_size(dots_bf16, 0);
    const int Bq    = get_dim_size(dots_bf16, 2);
    const int N_cap = get_dim_size(scores_u16, 0);
    const int apply_f8 = flags & 1;

    int ch_shift = 0;
    if (Bq < 24) {
        const int max_ch = W_blk >> 8;  // 256-block pairs
        if (max_ch >= 32)      ch_shift = 5;
        else if (max_ch >= 16) ch_shift = 4;
        else if (max_ch >= 8)  ch_shift = 3;
        else if (max_ch >= 4)  ch_shift = 2;
        else if (max_ch >= 2)  ch_shift = 1;
    }
    const int ch_mask = (1 << ch_shift) - 1;
    const int chunk_w = W_blk >> ch_shift;

    const ushort128 lane_u16 = read_lane_id_2b_b();
    const float64 z0 = 0.0f;
    const bfloat128 zbf = (bfloat128)0.0f;

    int max_w = N_cap - blk_start;
    if (max_w <= 0) return;
    if (max_w > W_blk) max_w = W_blk;

    if (!apply_f8) {
        #pragma clang loop unroll(disable)
        for (int item = start[1]; item < end[1]; ++item) {
            const int r = item >> ch_shift;
            const int c_start = (item & ch_mask) * chunk_w;
            int c_end = c_start + chunk_w;
            if (c_end > max_w) c_end = max_w;
            if (c_start >= c_end) continue;

            const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
            const int n_vis = (pos >= 0) ? ((pos + 1) >> 2) : 0;
            int vis_end = n_vis - blk_start;
            if (vis_end <= c_start) continue;
            if (vis_end > c_end) vis_end = c_end;
            const int full_vis = vis_end & ~127;

            int c = c_start;
            #pragma clang loop unroll(disable)
            for (; c + 255 < full_vis; c += 256) {
                const bfloat128 a0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c,       0, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 b0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c + 128, 0, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 a1 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c,       1, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 b1 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c + 128, 1, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 a2 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c,       2, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 b2 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c + 128, 2, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 a3 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c,       3, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 b3 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c + 128, 3, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 sa = (a0 + a1) + (a2 + a3);
                const bfloat128 sb = (b0 + b1) + (b2 + b3);
                v_bf16_st_tnsr((int5){blk_start + c,       r, 0, 0, 0}, scores_u16, sa);
                v_bf16_st_tnsr((int5){blk_start + c + 128, r, 0, 0, 0}, scores_u16, sb);
            }
            #pragma clang loop unroll(disable)
            for (; c < vis_end; c += 128) {
                const bfloat128 a0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c, 0, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 a1 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c, 1, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 a2 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c, 2, r, 0, 0}, dots_bf16), zbf);
                const bfloat128 a3 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){c, 3, r, 0, 0}, dots_bf16), zbf);
                bfloat128 sa = (a0 + a1) + (a2 + a3);
                if (c + 128 > vis_end) {
                    const ushort128 raw = *((const ushort128*)&sa);
                    const ushort128 m = v_u16_sel_less_u16_b(lane_u16, (unsigned short)(vis_end - c), raw, (ushort128)0u);
                    sa = *((const bfloat128*)&m);
                }
                const int left = max_w - c;
                if (left >= 128) v_bf16_st_tnsr((int5){blk_start + c, r, 0, 0, 0}, scores_u16, sa);
                else             v_bf16_st_tnsr_partial((int5){blk_start + c, r, 0, 0, 0}, scores_u16, sa, left - 1, 0);
            }
        }
        return;
    }

    #pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int r = item >> ch_shift;
        const int c_start = (item & ch_mask) * chunk_w;
        int c_end = c_start + chunk_w;
        if (c_end > max_w) c_end = max_w;
        if (c_start >= c_end) continue;

        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        const int n_vis = (pos >= 0) ? ((pos + 1) >> 2) : 0;
        int vis_end = n_vis - blk_start;
        if (vis_end <= c_start) continue;
        if (vis_end > c_end) vis_end = c_end;

        const float sq0 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, sq)) * scale;
        const float sq1 = s_f32_ld_g((__global__ float*)gen_addr((int5){1, r, 0, 0, 0}, sq)) * scale;
        const float sq2 = s_f32_ld_g((__global__ float*)gen_addr((int5){2, r, 0, 0, 0}, sq)) * scale;
        const float sq3 = s_f32_ld_g((__global__ float*)gen_addr((int5){3, r, 0, 0, 0}, sq)) * scale;

        #pragma clang loop unroll(disable)
        for (int c = c_start; c < vis_end; c += 128) {
            const float128 d0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, 0, r, 0, 0}, dots_bf16), SW_LINEAR);
            const float128 d1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, 1, r, 0, 0}, dots_bf16), SW_LINEAR);
            const float128 d2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, 2, r, 0, 0}, dots_bf16), SW_LINEAR);
            const float128 d3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, 3, r, 0, 0}, dots_bf16), SW_LINEAR);
            const float64 sk0 = v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, sk);
            const float64 sk1 = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, sk);
            float64 a0 = v_f32_max_b(d0.v1, z0) * sq0;
            float64 a1 = v_f32_max_b(d0.v2, z0) * sq0;
            a0 = v_f32_mac_b(v_f32_max_b(d1.v1, z0), sq1, a0);
            a1 = v_f32_mac_b(v_f32_max_b(d1.v2, z0), sq1, a1);
            a0 = v_f32_mac_b(v_f32_max_b(d2.v1, z0), sq2, a0);
            a1 = v_f32_mac_b(v_f32_max_b(d2.v2, z0), sq2, a1);
            a0 = v_f32_mac_b(v_f32_max_b(d3.v1, z0), sq3, a0);
            a1 = v_f32_mac_b(v_f32_max_b(d3.v2, z0), sq3, a1);
            bfloat128 out_bf = dm_f32_pair_to_bf16_linear(a0 * sk0, a1 * sk1);
            if (c + 128 > vis_end) {
                const ushort128 raw = *((const ushort128*)&out_bf);
                const ushort128 m = v_u16_sel_less_u16_b(lane_u16, (unsigned short)(vis_end - c), raw, (ushort128)0u);
                out_bf = *((const bfloat128*)&m);
            }
            const int left = max_w - c;
            if (left >= 128) v_bf16_st_tnsr((int5){blk_start + c, r, 0, 0, 0}, scores_u16, out_bf);
            else             v_bf16_st_tnsr_partial((int5){blk_start + c, r, 0, 0, 0}, scores_u16, out_bf, left - 1, 0);
        }
    }
}
