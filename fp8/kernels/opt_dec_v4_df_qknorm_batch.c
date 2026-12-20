// SPDX-License-Identifier: Apache-2.0
// Decode-V4 24-TPC Batched Draft QK-Norm + NeoX Full RoPE-128 (`opt_dec_v4_df_qknorm_batch.o`).
//   Single-launch across all B lanes (`B * 24` items on 24 TPCs; eliminates B serial launches!).
//   LUT-free (uses_hw_lut = 0), small_vlm = 1, < 32 KiB .text.
//
// Grid: B * 24 items on 24 TPCs:
//   bi    = item / 24     (0 .. B-1)
//   rem   = item - bi*24  (0 .. 23)
//   t     = rem / 3       (0 .. 7)
//   chunk = rem - t*3     (0 .. 2)
//   row   = (bi << 3) + t (0 .. B*8 - 1)
//
// Tensors (11, dim 0 fastest):
//   0 qkv_in    BF16 [2560, B*8]
//   1 q_norm    F32  [128]
//   2 k_norm    F32  [128]
//   3 dq_sx     F32  [1, B*8]       (contiguous per-row FP8 scale!)
//   4 dq_sw     F32  [2560]
//   5 cos_tab   F32  [64, max_rope]
//   6 sin_tab   F32  [64, max_rope]
//   7 meta      I32  [64, B]        (per-lane 256B block: meta[1, bi] = rope_base)
//   8 q_blk_out BF16 [128, 8, 16, B] (dim2 = kh*8 + t -> exact layout of [128, 8, 8, 2, B]!)
//   9 k_out     BF16 [128, 8, 2, B]
//  10 v_out     BF16 [128, 8, 2, B]
// SRFs (2):
//   S0 float eps (1e-6f), S1 int flags (bit 0: fold_dq)
#pragma clang fp contract(off)

#include "direct_math.h"

static inline float64 dfqb_ld_bf16_lin64(int5 coord, tensor t) {
    const uint64 u = v_u32_ld_tnsr_partial_b(coord, t, 63, 0, SW_UNPACK | SW_UNPCK_16_TO_32, (uint64)0);
    return as_float64(u << 16);
}

static inline void dfqb_norm_rope_pair_st(int qcol0, int qcol1, int row, int fold_dq, float64 xs,
                                          float64 nw_lo, float64 nw_hi, float64 c_v, float64 s_v, float eps,
                                          uchar256 c4, uchar256 c2, uchar256 c1,
                                          tensor qkv_in, tensor dq_sw,
                                          tensor out_t, int5 dst0, int5 dst1) {
    float64 lo0 = dfqb_ld_bf16_lin64((int5){qcol0,      row, 0, 0, 0}, qkv_in);
    float64 hi0 = dfqb_ld_bf16_lin64((int5){qcol0 + 64, row, 0, 0, 0}, qkv_in);
    float64 lo1 = dfqb_ld_bf16_lin64((int5){qcol1,      row, 0, 0, 0}, qkv_in);
    float64 hi1 = dfqb_ld_bf16_lin64((int5){qcol1 + 64, row, 0, 0, 0}, qkv_in);
    if (fold_dq) {
        const float64 sw0l = v_f32_ld_tnsr_b((int5){qcol0,      0, 0, 0, 0}, dq_sw);
        const float64 sw0h = v_f32_ld_tnsr_b((int5){qcol0 + 64, 0, 0, 0, 0}, dq_sw);
        const float64 sw1l = v_f32_ld_tnsr_b((int5){qcol1,      0, 0, 0, 0}, dq_sw);
        const float64 sw1h = v_f32_ld_tnsr_b((int5){qcol1 + 64, 0, 0, 0, 0}, dq_sw);
        lo0 = dm_bf16_round64(lo0 * (xs * sw0l));
        hi0 = dm_bf16_round64(hi0 * (xs * sw0h));
        lo1 = dm_bf16_round64(lo1 * (xs * sw1l));
        hi1 = dm_bf16_round64(hi1 * (xs * sw1h));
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

    const float64 n0l = dm_bf16_round64((lo0 * rrms0) * nw_lo);
    const float64 n0h = dm_bf16_round64((hi0 * rrms0) * nw_hi);
    const float64 n1l = dm_bf16_round64((lo1 * rrms1) * nw_lo);
    const float64 n1h = dm_bf16_round64((hi1 * rrms1) * nw_hi);

    v_bf16_st_tnsr(dst0, out_t, dm_f32_pair_to_bf16_linear(n0l * c_v - n0h * s_v, n0h * c_v + n0l * s_v));
    v_bf16_st_tnsr(dst1, out_t, dm_f32_pair_to_bf16_linear(n1l * c_v - n1h * s_v, n1h * c_v + n1l * s_v));
}

void main(tensor qkv_in, tensor q_norm, tensor k_norm, tensor dq_sx, tensor dq_sw,
          tensor cos_tab, tensor sin_tab, tensor meta,
          tensor q_blk_out, tensor k_out, tensor v_out,
          float eps, int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int fold_dq     = flags & 1;
    const int is_blk4     = (flags >> 1) & 1;
    const int items_per_b = is_blk4 ? 12 : 24;
    const int max_rope    = get_dim_size(cos_tab, 1) - 1;

    const float64 qn_lo = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, q_norm);
    const float64 qn_hi = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, q_norm);
    const float64 kn_lo = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, k_norm);
    const float64 kn_hi = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, k_norm);

    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8 = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4_u);
    const uchar256 c2 = *((const uchar256*)&c2_u);
    const uchar256 c1 = *((const uchar256*)&c1_u);

    int cached_bi = -1;
    int rope_base = 0;

    for (int item = start[1]; item < end[1]; ++item) {
        const int bi    = item / items_per_b;
        const int rem   = item - bi * items_per_b;
        const int t     = rem / 3;
        const int chunk = rem - t * 3;
        const int row   = is_blk4 ? ((bi << 2) + t) : ((bi << 3) + t);

        if (bi != cached_bi) {
            rope_base = s_i32_ld_g((__global__ int*)gen_addr((int5){1, bi, 0, 0, 0}, meta));
            cached_bi = bi;
        }

        int rpos = rope_base + t;
        if (rpos < 0) rpos = 0;
        if (rpos > max_rope) rpos = max_rope;

        const float64 c_v = v_f32_ld_tnsr_b((int5){0, rpos, 0, 0, 0}, cos_tab);
        const float64 s_v = v_f32_ld_tnsr_b((int5){0, rpos, 0, 0, 0}, sin_tab);
        float64 xs = 1.0f;
        if (fold_dq) {
            xs = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, row, 0, 0, 0}, dq_sx));
        }

        const int pair_beg = chunk * 3;
        const int pair_end = (chunk == 2) ? 8 : (pair_beg + 3);
#pragma nounroll
        for (int p = pair_beg; p < pair_end; ++p) {
            const int h0   = p << 1;
            const int kh   = h0 >> 3;
            const int g0   = h0 & 7;
            const int col0 = h0 << 7;
            const int qt   = is_blk4 ? ((kh << 2) + t) : ((kh << 3) + t);
            dfqb_norm_rope_pair_st(col0, col0 + 128, row, fold_dq, xs, qn_lo, qn_hi, c_v, s_v, eps,
                                   c4, c2, c1, qkv_in, dq_sw,
                                   q_blk_out, (int5){0, g0, qt, bi, 0}, (int5){0, g0 + 1, qt, bi, 0});
        }
        if (chunk == 2) {
            dfqb_norm_rope_pair_st(2048, 2176, row, fold_dq, xs, kn_lo, kn_hi, c_v, s_v, eps,
                                   c4, c2, c1, qkv_in, dq_sw,
                                   k_out, (int5){0, t, 0, bi, 0}, (int5){0, t, 1, bi, 0});
            if (fold_dq) {
                float64 v0l = dfqb_ld_bf16_lin64((int5){2304, row, 0, 0, 0}, qkv_in);
                float64 v0h = dfqb_ld_bf16_lin64((int5){2368, row, 0, 0, 0}, qkv_in);
                float64 v1l = dfqb_ld_bf16_lin64((int5){2432, row, 0, 0, 0}, qkv_in);
                float64 v1h = dfqb_ld_bf16_lin64((int5){2496, row, 0, 0, 0}, qkv_in);
                v0l *= xs * v_f32_ld_tnsr_b((int5){2304, 0, 0, 0, 0}, dq_sw);
                v0h *= xs * v_f32_ld_tnsr_b((int5){2368, 0, 0, 0, 0}, dq_sw);
                v1l *= xs * v_f32_ld_tnsr_b((int5){2432, 0, 0, 0, 0}, dq_sw);
                v1h *= xs * v_f32_ld_tnsr_b((int5){2496, 0, 0, 0, 0}, dq_sw);
                v_bf16_st_tnsr((int5){0, t, 0, bi, 0}, v_out, dm_f32_pair_to_bf16_linear(v0l, v0h));
                v_bf16_st_tnsr((int5){0, t, 1, bi, 0}, v_out, dm_f32_pair_to_bf16_linear(v1l, v1h));
            } else {
                v_bf16_st_tnsr((int5){0, t, 0, bi, 0}, v_out, v_bf16_ld_tnsr_b((int5){2304, row, 0, 0, 0}, qkv_in));
                v_bf16_st_tnsr((int5){0, t, 1, bi, 0}, v_out, v_bf16_ld_tnsr_b((int5){2432, row, 0, 0, 0}, qkv_in));
            }
        }
    }
}
