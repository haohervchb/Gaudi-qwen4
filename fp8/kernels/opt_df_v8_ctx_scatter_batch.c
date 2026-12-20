// SPDX-License-Identifier: Apache-2.0
// DFlash2 V8 Single-Launch 24-TPC Batched 5-Layer Context K-Norm + NeoX RoPE-128 + 5D Ring KV Scatter
// (`opt_df_v8_ctx_scatter_batch.o`).
//   Eliminates B separate launches and per-slot address patching! Reads `ctx_pos` and `slot_ids` from PCIe RAM
//   and scatters directly into the 5D KV pool `[128, 2048, 2, 5, max_slots]`.
//   Dual-head paired K-norm + RoPE for 2x VPU utilization. LUT-free, small_vlm = 1, < 32 KiB .text.
//
// Tensors (10 <= 16 TPC limit, dim 0 fastest):
//   0  qkv_in   BF16 [2560, T_tot]               (5 layers * 512 cols: K0, K1, V0, V1)
//   1  k_norm   F32  [128, 5]                    (UNSHIFTED * w!)
//   2  dq_sx    F32  [1, T_tot]                  (if fold_dq=1)
//   3  dq_sw    F32  [2560]                      (linear col scale `s`, NOT interleaved, if fold_dq=1)
//   4  cos_tab  F32  [64, max_rope_seq]
//   5  sin_tab  F32  [64, max_rope_seq]
//   6  ctx_pos  I32  [T_tot]                     (< 0 skips scatter!)
//   7  slot_ids I32  [B]                         (slot_id per lane bi = t / ctx_stride)
//   8  k_cache  BF16 [128, 2048, 2, 5, max_slots]
//   9  v_cache  BF16 [128, 2048, 2, 5, max_slots]
//
// Scalar SRFs (3):
//   S0 float eps        (1e-6f)
//   S1 int   ctx_stride (tokens per lane: 1, 2, 4, or 8)
//   S2 int   flags      (bit 0: fold_dq)
//
// Grid: T_tot * 5 items on 24 TPCs (t = item / 5, li = item - t * 5).
#pragma clang fp contract(off)

#include "direct_math.h"

static inline float64 dfcs_ld_bf16_lin64(int5 coord, tensor t) {
    const uint64 u = v_u32_ld_tnsr_partial_b(coord, t, 63, 0, SW_UNPACK | SW_UNPCK_16_TO_32, (uint64)0);
    return as_float64(u << 16);
}

void main(tensor qkv_in, tensor k_norm, tensor dq_sx, tensor dq_sw,
          tensor cos_tab, tensor sin_tab, tensor ctx_pos, tensor slot_ids,
          tensor k_cache, tensor v_cache,
          float eps, int ctx_stride, int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int fold_dq  = flags & 1;
    const int stride   = (ctx_stride > 0) ? ctx_stride : 1;
    const int max_rope = get_dim_size(cos_tab, 1) - 1;

    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8  = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4_u);
    const uchar256 c2 = *((const uchar256*)&c2_u);
    const uchar256 c1 = *((const uchar256*)&c1_u);

    int cached_t = -1;
    int pos = -1;
    int sid = 0;
    float64 c_v = 1.0f;
    float64 s_v = 0.0f;
    float64 xs  = 1.0f;

#pragma nounroll
    for (int item = start[1]; item < end[1]; ++item) {
        const int t  = item / 5;
        const int li = item - t * 5;

        if (t != cached_t) {
            cached_t = t;
            pos = s_i32_ld_g((__global__ int*)gen_addr((int5){t, 0, 0, 0, 0}, ctx_pos));
            if (pos >= 0) {
                const int bi = t / stride;
                sid = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, slot_ids));
                const int rpos = (pos <= max_rope) ? pos : max_rope;
                c_v = v_f32_ld_tnsr_b((int5){0, rpos, 0, 0, 0}, cos_tab);
                s_v = v_f32_ld_tnsr_b((int5){0, rpos, 0, 0, 0}, sin_tab);
                if (fold_dq) {
                    xs = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, t, 0, 0, 0}, dq_sx));
                }
            }
        }
        if (pos < 0) continue;

        const int ring_sl  = pos & 2047;
        const int base_col = li << 9;
        const int kcol0    = base_col;
        const int kcol1    = base_col + 128;
        const int vcol0    = base_col + 256;
        const int vcol1    = base_col + 384;

        const float64 kn_lo = v_f32_ld_tnsr_b((int5){0,  li, 0, 0, 0}, k_norm);
        const float64 kn_hi = v_f32_ld_tnsr_b((int5){64, li, 0, 0, 0}, k_norm);

        float64 lo0 = dfcs_ld_bf16_lin64((int5){kcol0,      t, 0, 0, 0}, qkv_in);
        float64 hi0 = dfcs_ld_bf16_lin64((int5){kcol0 + 64, t, 0, 0, 0}, qkv_in);
        float64 lo1 = dfcs_ld_bf16_lin64((int5){kcol1,      t, 0, 0, 0}, qkv_in);
        float64 hi1 = dfcs_ld_bf16_lin64((int5){kcol1 + 64, t, 0, 0, 0}, qkv_in);
        if (fold_dq) {
            lo0 = dm_bf16_round64(lo0 * (xs * v_f32_ld_tnsr_b((int5){kcol0,      0, 0, 0, 0}, dq_sw)));
            hi0 = dm_bf16_round64(hi0 * (xs * v_f32_ld_tnsr_b((int5){kcol0 + 64, 0, 0, 0, 0}, dq_sw)));
            lo1 = dm_bf16_round64(lo1 * (xs * v_f32_ld_tnsr_b((int5){kcol1,      0, 0, 0, 0}, dq_sw)));
            hi1 = dm_bf16_round64(hi1 * (xs * v_f32_ld_tnsr_b((int5){kcol1 + 64, 0, 0, 0, 0}, dq_sw)));
        }

        float64 sq0 = v_f32_mac_b(lo0, lo0, hi0 * hi0);
        float64 sq1 = v_f32_mac_b(lo1, lo1, hi1 * hi1);
        sq0 += v_f32_mov_dual_group_all_b(sq0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, sq0);
        sq1 += v_f32_mov_dual_group_all_b(sq1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, sq1);
        sq0 += v_f32_mov_dual_group_all_b(sq0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, sq0);
        sq1 += v_f32_mov_dual_group_all_b(sq1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, sq1);
        sq0 += v_f32_mov_group_b(sq0, DM_ALL_MASK, DM_SWAP_GRP, sq0);
        sq1 += v_f32_mov_group_b(sq1, DM_ALL_MASK, DM_SWAP_GRP, sq1);
        sq0 += v_f32_shuffle_b(sq0, c4, 0, sq0);
        sq1 += v_f32_shuffle_b(sq1, c4, 0, sq1);
        sq0 += v_f32_shuffle_b(sq0, c2, 0, sq0);
        sq1 += v_f32_shuffle_b(sq1, c2, 0, sq1);
        sq0 += v_f32_shuffle_b(sq0, c1, 0, sq0);
        sq1 += v_f32_shuffle_b(sq1, c1, 0, sq1);

        const float64 rrms0 = dm_rsqrt(sq0 * (1.0f / 128.0f) + eps);
        const float64 rrms1 = dm_rsqrt(sq1 * (1.0f / 128.0f) + eps);

        const float64 n0l = dm_bf16_round64((lo0 * rrms0) * kn_lo);
        const float64 n0h = dm_bf16_round64((hi0 * rrms0) * kn_hi);
        const float64 n1l = dm_bf16_round64((lo1 * rrms1) * kn_lo);
        const float64 n1h = dm_bf16_round64((hi1 * rrms1) * kn_hi);

        v_bf16_st_tnsr((int5){0, ring_sl, 0, li, sid}, k_cache,
                       dm_f32_pair_to_bf16_linear(n0l * c_v - n0h * s_v, n0h * c_v + n0l * s_v));
        v_bf16_st_tnsr((int5){0, ring_sl, 1, li, sid}, k_cache,
                       dm_f32_pair_to_bf16_linear(n1l * c_v - n1h * s_v, n1h * c_v + n1l * s_v));

        if (fold_dq) {
            float64 v0l = dfcs_ld_bf16_lin64((int5){vcol0,      t, 0, 0, 0}, qkv_in);
            float64 v0h = dfcs_ld_bf16_lin64((int5){vcol0 + 64, t, 0, 0, 0}, qkv_in);
            float64 v1l = dfcs_ld_bf16_lin64((int5){vcol1,      t, 0, 0, 0}, qkv_in);
            float64 v1h = dfcs_ld_bf16_lin64((int5){vcol1 + 64, t, 0, 0, 0}, qkv_in);
            v0l *= xs * v_f32_ld_tnsr_b((int5){vcol0,      0, 0, 0, 0}, dq_sw);
            v0h *= xs * v_f32_ld_tnsr_b((int5){vcol0 + 64, 0, 0, 0, 0}, dq_sw);
            v1l *= xs * v_f32_ld_tnsr_b((int5){vcol1,      0, 0, 0, 0}, dq_sw);
            v1h *= xs * v_f32_ld_tnsr_b((int5){vcol1 + 64, 0, 0, 0, 0}, dq_sw);
            v_bf16_st_tnsr((int5){0, ring_sl, 0, li, sid}, v_cache, dm_f32_pair_to_bf16_linear(v0l, v0h));
            v_bf16_st_tnsr((int5){0, ring_sl, 1, li, sid}, v_cache, dm_f32_pair_to_bf16_linear(v1l, v1h));
        } else {
            v_bf16_st_tnsr((int5){0, ring_sl, 0, li, sid}, v_cache, v_bf16_ld_tnsr_b((int5){vcol0, t, 0, 0, 0}, qkv_in));
            v_bf16_st_tnsr((int5){0, ring_sl, 1, li, sid}, v_cache, v_bf16_ld_tnsr_b((int5){vcol1, t, 0, 0, 0}, qkv_in));
        }
    }
}
