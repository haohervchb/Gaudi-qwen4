// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernels for True C=8 Multi-Slot Batched DFlash2Drafter.
// 100% LUT-free (`small_vlm = 0`, 80 KiB Large-VLM), strictly < 32 KiB .text per ELF, ZERO V->S, ZERO UND!
//
// Compiled via `-DDF2B_OP=<0..7>` into 8 compact L1I-resident ELFs in `kernels/build_df2_batch/`:
//   DF2B_OP == 0 : df2_batch_grouped_conv      (DFlashGroupedConv side=0/1 respecting K_block slot boundaries)
//   DF2B_OP == 1 : df2_batch_conv_fin_res_norm (Fused conv finish side=1 + res + RMSNorm + optional draft compact)
//   DF2B_OP == 2 : df2_batch_qknorm_rope       (Per-slot q/k_norm + NeoX-128 RoPE + 5D KV pool scatter)
//   DF2B_OP == 3 : df2_batch_attn_split        (24-TPC Block-64 64-key butterfly Split-KV over 5D KV pool)
//   DF2B_OP == 4 : df2_batch_attn_merge        (24-TPC exact LSE merge across n_splits -> flat [2048, R] BF16)
//   DF2B_OP == 5 : df2_batch_tap_gather        (24-TPC gather of N_ing accepted Tap-A rows -> SRAM [10240, R_ing])
//   DF2B_OP == 6 : df2_batch_ingest_knorm_5l   (24-TPC 5L K-norm + NeoX-128 RoPE + 5D KV pool scatter)
//   DF2B_OP == 7 : df2_batch_vocab_top16       (24-TPC 8-tile Radix-2 SQZ top-16 for Rd<=40, full 248320 vocab!)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef DF2B_OP
#define DF2B_OP 0
#endif

static inline __attribute__((unused)) bfloat128 df2b_f32_pair_to_bf16_hw(float64 lo, float64 hi) {
    const float128 p = {lo, hi};
    return convert_float128_to_bfloat128(p, SW_LINEAR);
}

// Exact shift-10 reciprocal multiplier for K_block in {2, 3, 4, 6} (exact up to r <= 511!):
//   K=2 -> 512, K=3 -> 342, K=4 -> 256, K=6 -> 171.
static inline __attribute__((unused)) unsigned int df2b_k_mul(int k_block) {
    if (k_block == 2) return 512u;
    if (k_block == 3) return 342u;
    if (k_block == 4) return 256u;
    return 171u;
}

// Exact division-free `r / k_block` for K_block in {2, 3, 4, 6}, 0 <= r <= 511.
static inline __attribute__((unused)) int df2b_div_k(int r, int k_block) {
    return (int)(((unsigned int)r * df2b_k_mul(k_block)) >> 10);
}

// Exact integer division `x / d` for 0 <= x <= 20000 and d in {1..8}, zero libcalls!
static inline __attribute__((unused)) int df2b_div_small(int x, int d) {
    const unsigned int ux = (unsigned int)x;
    if (d == 1) return x;
    if (d == 2) return (int)(ux >> 1);
    if (d == 3) return (int)((ux * 87382u) >> 18);
    if (d == 4) return (int)(ux >> 2);
    if (d == 5) return (int)((ux * 52429u) >> 18);
    if (d == 6) return (int)((ux * 43691u) >> 18);
    if (d == 7) return (int)((ux * 37450u) >> 18);
    return (int)(ux >> 3);
}

// =============================================================================
// DF2B_OP == 0: df2_batch_grouped_conv
//   Exact DFlashGroupedConv (k=2, g=16, H=2048) over R = B * K_block rows, resetting tap-1
//   at every slot boundary (`local_j == 0`) so slots NEVER bleed into each other!
//   Tensors (4):
//     0 in0   z           [2048, R]    BF16
//     1 in1   base_kernel [2048, 2, 2] F32
//     2 in2   delta_all   [512, R]     BF16
//     3 out0  y           [2048, R]    BF16
//   SRFs (2): int side (0 or 1), int k_block (4 or 6).
//   Grid: dim 1 = item in [0 .. 2 * R)  (j = item >> 1, hf = item & 1 -> 24 TPCs!).
// =============================================================================
#if (DF2B_OP == 0)

#define DF2B_CONV_256(DG_SRC, COL_OFF) do {                                                             \
    const int cb_ = (COL_OFF);                                                                          \
    const float64 dg0_ = v_f32_mov_dual_group_all_b(d64_t0, DM_ALL_MASK,                                \
                                                    DG_SRC, DG_SRC, DG_SRC, DG_SRC, DM_ALL_DG, d64_t0); \
    const float64 sw0_ = v_f32_mov_group_b(dg0_, DM_ALL_MASK, DM_SWAP_GRP, dg0_);                       \
    const float64 lo0_ = v_f32_sel_eq_i32_b(lane_bit3, 0, dg0_, sw0_);                                  \
    const float64 hi0_ = v_f32_sel_eq_i32_b(lane_bit3, 0, sw0_, dg0_);                                  \
    const float64 dt0_0_ = v_f32_shuffle_b(lo0_, m0123, 0, lo0_);                                       \
    const float64 dt0_1_ = v_f32_shuffle_b(lo0_, m4567, 0, lo0_);                                       \
    const float64 dt0_2_ = v_f32_shuffle_b(hi0_, m0123, 0, hi0_);                                       \
    const float64 dt0_3_ = v_f32_shuffle_b(hi0_, m4567, 0, hi0_);                                       \
    const float128 zc0_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cb_,       j, 0, 0, 0}, in0), SW_LINEAR); \
    const float128 zc1_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cb_ + 128, j, 0, 0, 0}, in0), SW_LINEAR); \
    float64 o0_ = (v_f32_ld_tnsr_b((int5){cb_ +   0, 0, side, 0, 0}, in1) + dt0_0_) * zc0_.v1;          \
    float64 o1_ = (v_f32_ld_tnsr_b((int5){cb_ +  64, 0, side, 0, 0}, in1) + dt0_1_) * zc0_.v2;          \
    float64 o2_ = (v_f32_ld_tnsr_b((int5){cb_ + 128, 0, side, 0, 0}, in1) + dt0_2_) * zc1_.v1;          \
    float64 o3_ = (v_f32_ld_tnsr_b((int5){cb_ + 192, 0, side, 0, 0}, in1) + dt0_3_) * zc1_.v2;          \
    if (local_j >= 1) {                                                                                 \
        const float64 dg1_ = v_f32_mov_dual_group_all_b(d64_t1, DM_ALL_MASK,                            \
                                                        DG_SRC, DG_SRC, DG_SRC, DG_SRC, DM_ALL_DG, d64_t1); \
        const float64 sw1_ = v_f32_mov_group_b(dg1_, DM_ALL_MASK, DM_SWAP_GRP, dg1_);                   \
        const float64 lo1_ = v_f32_sel_eq_i32_b(lane_bit3, 0, dg1_, sw1_);                              \
        const float64 hi1_ = v_f32_sel_eq_i32_b(lane_bit3, 0, sw1_, dg1_);                              \
        const float64 dt1_0_ = v_f32_shuffle_b(lo1_, m0123, 0, lo1_);                                   \
        const float64 dt1_1_ = v_f32_shuffle_b(lo1_, m4567, 0, lo1_);                                   \
        const float64 dt1_2_ = v_f32_shuffle_b(hi1_, m0123, 0, hi1_);                                   \
        const float64 dt1_3_ = v_f32_shuffle_b(hi1_, m4567, 0, hi1_);                                   \
        const float128 zp0_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cb_,       j - 1, 0, 0, 0}, in0), SW_LINEAR); \
        const float128 zp1_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cb_ + 128, j - 1, 0, 0, 0}, in0), SW_LINEAR); \
        o0_ = v_f32_mac_b(v_f32_ld_tnsr_b((int5){cb_ +   0, 1, side, 0, 0}, in1) + dt1_0_, zp0_.v1, o0_); \
        o1_ = v_f32_mac_b(v_f32_ld_tnsr_b((int5){cb_ +  64, 1, side, 0, 0}, in1) + dt1_1_, zp0_.v2, o1_); \
        o2_ = v_f32_mac_b(v_f32_ld_tnsr_b((int5){cb_ + 128, 1, side, 0, 0}, in1) + dt1_2_, zp1_.v1, o2_); \
        o3_ = v_f32_mac_b(v_f32_ld_tnsr_b((int5){cb_ + 192, 1, side, 0, 0}, in1) + dt1_3_, zp1_.v2, o3_); \
    }                                                                                                   \
    v_bf16_st_tnsr((int5){cb_,       j, 0, 0, 0}, out0, df2b_f32_pair_to_bf16_hw(o0_, o1_));            \
    v_bf16_st_tnsr((int5){cb_ + 128, j, 0, 0, 0}, out0, df2b_f32_pair_to_bf16_hw(o2_, o3_));            \
} while (0)

void main(tensor in0, tensor in1, tensor in2, tensor out0, int side, int k_block) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const uint64 raw_lid = read_lane_id_4b_b();
    const int64 lane_bit3 = as_int64(raw_lid & 8u);
    const uint64 dg_id = (raw_lid >> 4) & 3u;
    const uint64 m0123_u = (dg_id | 0x80u) * 0x01010101u;
    const uint64 m4567_u = ((dg_id + 4u) | 0x80u) * 0x01010101u;
    const uchar256 m0123 = *((const uchar256*)&m0123_u);
    const uchar256 m4567 = *((const uchar256*)&m4567_u);
    const int side_col = side << 8;

    for (int item = start[1]; item < end[1]; ++item) {
        const int j = item >> 1;
        const int hf = item & 1;
        const int col_base = hf << 10;
        const int b_idx = df2b_div_k(j, k_block);
        const int local_j = j - b_idx * k_block;

        const float128 dt0 = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){side_col, j, 0, 0, 0}, in2), SW_LINEAR);
        const float64 d64_t0 = hf ? dt0.v2 : dt0.v1;

        float64 d64_t1 = 0.0f;
        if (local_j >= 1) {
            const float128 dt1 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){side_col + 128, j, 0, 0, 0}, in2), SW_LINEAR);
            d64_t1 = hf ? dt1.v2 : dt1.v1;
        }

        DF2B_CONV_256(0, col_base +   0);
        DF2B_CONV_256(1, col_base + 256);
        DF2B_CONV_256(2, col_base + 512);
        DF2B_CONV_256(3, col_base + 768);
    }
}

#endif  // DF2B_OP == 0

// =============================================================================
// DF2B_OP == 1: df2_batch_conv_fin_res_norm
//   Fused DFlashGroupedConv.finish (side=1, k=2, g=16) + residual add + 1-centered RMSNorm
//   over R = B * K_block rows, respecting K_block slot boundaries!
//   flags & 1 (`compact_draft`): final layer mode — skips storing anchor rows (`local_j == 0`)
//   to out0, and compacts draft rows (`local_j >= 1`) directly into `out0[2048, B*(K-1)]`!
//   Tensors (7):
//     0 in0   z           [2048, R]      BF16
//     1 in1   base_kernel [2048, 2, 2]   F32
//     2 in2   delta_all   [512, R]       BF16
//     3 in3   res_in      [2048, R]      BF16
//     4 in4   norm_w      [2048]         F32
//     5 out0  norm_out    [2048, R/Rd]   BF16
//     6 out1  res_out     [2048, R]      BF16
//   SRFs (3): float eps, int k_block, int flags.
//   Grid: dim 1 = j in [0 .. R).
// =============================================================================
#if (DF2B_OP == 1)

__local__ bfloat128 df2b_crn_buf[16];  // 4 KiB VLM

#define DF2B_CFN_256(DG_SRC, COL_OFF) do {                                                              \
    const int cb_ = (COL_OFF);                                                                          \
    const int t0_ = cb_ >> 7;                                                                           \
    const float64 dg0_ = v_f32_mov_dual_group_all_b(d64_t0, DM_ALL_MASK,                                \
                                                    DG_SRC, DG_SRC, DG_SRC, DG_SRC, DM_ALL_DG, d64_t0); \
    const float64 sw0_ = v_f32_mov_group_b(dg0_, DM_ALL_MASK, DM_SWAP_GRP, dg0_);                       \
    const float64 lo0_ = v_f32_sel_eq_i32_b(lane_bit3, 0, dg0_, sw0_);                                  \
    const float64 hi0_ = v_f32_sel_eq_i32_b(lane_bit3, 0, sw0_, dg0_);                                  \
    const float64 dt0_0_ = v_f32_shuffle_b(lo0_, m0123, 0, lo0_);                                       \
    const float64 dt0_1_ = v_f32_shuffle_b(lo0_, m4567, 0, lo0_);                                       \
    const float64 dt0_2_ = v_f32_shuffle_b(hi0_, m0123, 0, hi0_);                                       \
    const float64 dt0_3_ = v_f32_shuffle_b(hi0_, m4567, 0, hi0_);                                       \
    const float128 zc0_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cb_,       j, 0, 0, 0}, in0), SW_LINEAR); \
    const float128 zc1_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cb_ + 128, j, 0, 0, 0}, in0), SW_LINEAR); \
    float64 o0_ = (v_f32_ld_tnsr_b((int5){cb_ +   0, 0, 1, 0, 0}, in1) + dt0_0_) * zc0_.v1;             \
    float64 o1_ = (v_f32_ld_tnsr_b((int5){cb_ +  64, 0, 1, 0, 0}, in1) + dt0_1_) * zc0_.v2;             \
    float64 o2_ = (v_f32_ld_tnsr_b((int5){cb_ + 128, 0, 1, 0, 0}, in1) + dt0_2_) * zc1_.v1;             \
    float64 o3_ = (v_f32_ld_tnsr_b((int5){cb_ + 192, 0, 1, 0, 0}, in1) + dt0_3_) * zc1_.v2;             \
    if (local_j >= 1) {                                                                                 \
        const float64 dg1_ = v_f32_mov_dual_group_all_b(d64_t1, DM_ALL_MASK,                            \
                                                        DG_SRC, DG_SRC, DG_SRC, DG_SRC, DM_ALL_DG, d64_t1); \
        const float64 sw1_ = v_f32_mov_group_b(dg1_, DM_ALL_MASK, DM_SWAP_GRP, dg1_);                   \
        const float64 lo1_ = v_f32_sel_eq_i32_b(lane_bit3, 0, dg1_, sw1_);                              \
        const float64 hi1_ = v_f32_sel_eq_i32_b(lane_bit3, 0, sw1_, dg1_);                              \
        const float64 dt1_0_ = v_f32_shuffle_b(lo1_, m0123, 0, lo1_);                                   \
        const float64 dt1_1_ = v_f32_shuffle_b(lo1_, m4567, 0, lo1_);                                   \
        const float64 dt1_2_ = v_f32_shuffle_b(hi1_, m0123, 0, hi1_);                                   \
        const float64 dt1_3_ = v_f32_shuffle_b(hi1_, m4567, 0, hi1_);                                   \
        const float128 zp0_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cb_,       j - 1, 0, 0, 0}, in0), SW_LINEAR); \
        const float128 zp1_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cb_ + 128, j - 1, 0, 0, 0}, in0), SW_LINEAR); \
        o0_ = v_f32_mac_b(v_f32_ld_tnsr_b((int5){cb_ +   0, 1, 1, 0, 0}, in1) + dt1_0_, zp0_.v1, o0_);  \
        o1_ = v_f32_mac_b(v_f32_ld_tnsr_b((int5){cb_ +  64, 1, 1, 0, 0}, in1) + dt1_1_, zp0_.v2, o1_);  \
        o2_ = v_f32_mac_b(v_f32_ld_tnsr_b((int5){cb_ + 128, 1, 1, 0, 0}, in1) + dt1_2_, zp1_.v1, o2_);  \
        o3_ = v_f32_mac_b(v_f32_ld_tnsr_b((int5){cb_ + 192, 1, 1, 0, 0}, in1) + dt1_3_, zp1_.v2, o3_);  \
    }                                                                                                   \
    const bfloat128 c0_ = df2b_f32_pair_to_bf16_hw(o0_, o1_);                                           \
    const bfloat128 c1_ = df2b_f32_pair_to_bf16_hw(o2_, o3_);                                           \
    const float64_pair_t fc0_ = v_convert_bf16_to_f32_all_b(c0_);                                       \
    const float64_pair_t fc1_ = v_convert_bf16_to_f32_all_b(c1_);                                       \
    const float64_pair_t fr0_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){cb_,       j, 0, 0, 0}, in3)); \
    const float64_pair_t fr1_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){cb_ + 128, j, 0, 0, 0}, in3)); \
    const bfloat128 rb0_ = v_convert_f32_to_bf16_all_b((float64_pair_t){fr0_.v1 + fc0_.v1, fr0_.v2 + fc0_.v2}); \
    const bfloat128 rb1_ = v_convert_f32_to_bf16_all_b((float64_pair_t){fr1_.v1 + fc1_.v1, fr1_.v2 + fc1_.v2}); \
    v_bf16_st_tnsr((int5){cb_,       j, 0, 0, 0}, out1, rb0_);                                          \
    v_bf16_st_tnsr((int5){cb_ + 128, j, 0, 0, 0}, out1, rb1_);                                          \
    df2b_crn_buf[t0_]     = rb0_;                                                                       \
    df2b_crn_buf[t0_ + 1] = rb1_;                                                                       \
    const float64_pair_t f0_ = v_convert_bf16_to_f32_all_b(rb0_);                                       \
    const float64_pair_t f1_ = v_convert_bf16_to_f32_all_b(rb1_);                                       \
    mx = v_f32_max_b(mx, v_f32_max_b(v_f32_max_b(v_f32_abs_b(f0_.v1), v_f32_abs_b(f0_.v2)),             \
                                     v_f32_max_b(v_f32_abs_b(f1_.v1), v_f32_abs_b(f1_.v2))));           \
} while (0)

void main(tensor in0, tensor in1, tensor in2, tensor in3, tensor in4,
          tensor out0, tensor out1, float eps, int k_block, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const int compact_draft = flags & 1;
    const uint64 raw_lid = read_lane_id_4b_b();
    const int64 lane_bit3 = as_int64(raw_lid & 8u);
    const uint64 dg_id = (raw_lid >> 4) & 3u;
    const uint64 m0123_u = (dg_id | 0x80u) * 0x01010101u;
    const uint64 m4567_u = ((dg_id + 4u) | 0x80u) * 0x01010101u;
    const uchar256 m0123 = *((const uchar256*)&m0123_u);
    const uchar256 m4567 = *((const uchar256*)&m4567_u);
    const float inv_d = 1.0f / 2048.0f;

    for (int j = start[1]; j < end[1]; ++j) {
        const int b_idx = df2b_div_k(j, k_block);
        const int local_j = j - b_idx * k_block;
        if (compact_draft && local_j == 0) continue;  // Final layer skips anchor rows!

        const float128 dt0 = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){256, j, 0, 0, 0}, in2), SW_LINEAR);
        float128 dt1 = {{0}, {0}};
        if (local_j >= 1) {
            dt1 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){384, j, 0, 0, 0}, in2), SW_LINEAR);
        }

        float64 mx = 0.0f;
#pragma nounroll
        for (int hf = 0; hf < 2; ++hf) {
            const int col_base = hf << 10;
            const float64 d64_t0 = hf ? dt0.v2 : dt0.v1;
            const float64 d64_t1 = hf ? dt1.v2 : dt1.v1;
            DF2B_CFN_256(0, col_base +   0);
            DF2B_CFN_256(1, col_base + 256);
            DF2B_CFN_256(2, col_base + 512);
            DF2B_CFN_256(3, col_base + 768);
        }

        const float64 mx_row = dm_row_max(mx);
        const bool64 is_big = v_f32_cmp_grt_b(mx_row, 1.0e15f);
        const float64 sc_in = v_f32_mov_vb(dm_rcp(mx_row), 0, (float64)1.0f, is_big, 0);

        float64 sq0 = 0.0f, sq1 = 0.0f;
#pragma nounroll
        for (int t = 0; t < 16; t += 2) {
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(df2b_crn_buf[t]);
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(df2b_crn_buf[t + 1]);
            const float64 a0 = f0.v1 * sc_in, b0 = f0.v2 * sc_in;
            const float64 a1 = f1.v1 * sc_in, b1 = f1.v2 * sc_in;
            sq0 = v_f32_mac_b(a0, a0, v_f32_mac_b(b0, b0, sq0));
            sq1 = v_f32_mac_b(a1, a1, v_f32_mac_b(b1, b1, sq1));
        }
        const float64 sum_sq = dm_row_sum(sq0 + sq1);
        const float64 rrms_eff = dm_rsqrt(sum_sq * inv_d + (eps * sc_in) * sc_in) * sc_in;

        const int out_row = compact_draft ? (b_idx * (k_block - 1) + (local_j - 1)) : j;
#pragma nounroll
        for (int t = 0; t < 16; ++t) {
            const int off = t << 7;
            const float128 fl = convert_bfloat128_to_float128(df2b_crn_buf[t], SW_LINEAR);
            const float64 w0 = v_f32_ld_tnsr_b((int5){off,      0, 0, 0, 0}, in4);
            const float64 w1 = v_f32_ld_tnsr_b((int5){off + 64, 0, 0, 0, 0}, in4);
            const float64 y0 = (fl.v1 * rrms_eff) * w0;
            const float64 y1 = (fl.v2 * rrms_eff) * w1;
            v_bf16_st_tnsr((int5){off, out_row, 0, 0, 0}, out0, df2b_f32_pair_to_bf16_hw(y0, y1));
        }
    }
}

#endif  // DF2B_OP == 1

// Shared helper: 1-centered RMSNorm(D=128) + BF16 round + NeoX-128 RoPE (bit-exact with C=1!)
#if (DF2B_OP == 2) || (DF2B_OP == 6) || (DF2B_OP == 9)
static inline bfloat128 df2b_norm_rope_d128(
    bfloat128 x_bf, float64 w_lo, float64 w_hi,
    float64 cos64, float64 sin64, float eps)
{
    const float128 xf = convert_bfloat128_to_float128(x_bf, SW_LINEAR);
    const float64 mx = dm_row_max(v_f32_max_b(v_f32_abs_b(xf.v1), v_f32_abs_b(xf.v2)));
    const float64 sc = v_f32_mov_vb(dm_rcp(mx), 0, (float64)1.0f, v_f32_cmp_grt_b(mx, 1.0e15f), 0);
    const float64 s0 = xf.v1 * sc;
    const float64 s1 = xf.v2 * sc;
    const float64 sq = v_f32_mac_b(s0, s0, s1 * s1);
    const float64 rrms = dm_rsqrt(dm_row_sum(sq) * (1.0f / 128.0f) + (eps * sc) * sc);

    const float64 n0 = dm_bf16_round64((s0 * rrms) * w_lo);
    const float64 n1 = dm_bf16_round64((s1 * rrms) * w_hi);

    const float64 r0 = v_f32_mac_b(-n1, sin64, n0 * cos64);
    const float64 r1 = v_f32_mac_b( n0, sin64, n1 * cos64);
    return df2b_f32_pair_to_bf16_hw(r0, r1);
}
#endif

// =============================================================================
// DF2B_OP == 2: df2_batch_qknorm_rope
//   24-TPC per-slot Q/K 1-centered RMSNorm + NeoX-128 RoPE + 5D KV pool scatter.
//   Tensors (10):
//     0 in0   q_raw        [2048, R]                       BF16
//     1 in1   kv_raw       [512, R]                        BF16
//     2 in2   q_norm       [128]                           F32
//     3 in3   k_norm       [128]                           F32
//     4 in4   cos_tab      [64, max_pos]                   F32
//     5 in5   sin_tab      [64, max_pos]                   F32
//     6 in6   batch_meta   [64, 6]                         I32  (row0=slot_id, row1=pos_start)
//     7 out0  q_rot        [128, 16, R]                    BF16
//     8 out1  k_cache_pool [128, kv_cap, 2, 5, max_slots]  BF16 (5D!)
//     9 out2  v_cache_pool [128, kv_cap, 2, 5, max_slots]  BF16 (5D!)
//   SRFs (4): float eps, int kv_mask, int k_block, int layer_id.
//   Grid: dim 1 = r in [0 .. R).
// =============================================================================
#if (DF2B_OP == 2)

void main(tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5, tensor in6,
          tensor out0, tensor out1, tensor out2,
          float eps, int kv_mask, int k_block, int layer_id) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const int max_pos = get_dim_size(in4, 1);
    const float64 qw_lo = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in2);
    const float64 qw_hi = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in2);
    const float64 kw_lo = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in3);
    const float64 kw_hi = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in3);

#pragma nounroll
    for (int r = start[1]; r < end[1]; ++r) {
        const int b = df2b_div_k(r, k_block);
        const int lj = r - b * k_block;
        const int slot = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, in6));
        const int pos  = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 1, 0, 0, 0}, in6)) + lj;
        const int p    = ((unsigned int)pos < (unsigned int)max_pos) ? pos : 0;
        const int sl   = pos & kv_mask;

        const float64 cos64 = v_f32_ld_tnsr_b((int5){0, p, 0, 0, 0}, in4);
        const float64 sin64 = v_f32_ld_tnsr_b((int5){0, p, 0, 0, 0}, in5);

#pragma nounroll
        for (int h = 0; h < 2; ++h) {
            const bfloat128 k_raw = v_bf16_ld_tnsr_b((int5){h << 7, r, 0, 0, 0}, in1);
            const bfloat128 v_raw = v_bf16_ld_tnsr_b((int5){256 + (h << 7), r, 0, 0, 0}, in1);
            const bfloat128 k_rot = df2b_norm_rope_d128(k_raw, kw_lo, kw_hi, cos64, sin64, eps);
            v_bf16_st_tnsr((int5){0, sl, h, layer_id, slot}, out1, k_rot);
            v_bf16_st_tnsr((int5){0, sl, h, layer_id, slot}, out2, v_raw);
        }

#pragma nounroll
        for (int h = 0; h < 16; ++h) {
            const bfloat128 q_raw = v_bf16_ld_tnsr_b((int5){h << 7, r, 0, 0, 0}, in0);
            const bfloat128 q_rot = df2b_norm_rope_d128(q_raw, qw_lo, qw_hi, cos64, sin64, eps);
            v_bf16_st_tnsr((int5){0, h, r, 0, 0}, out0, q_rot);
        }
    }
}

#endif  // DF2B_OP == 2

// =============================================================================
// DF2B_OP == 3: df2_batch_attn_split
//   24-TPC Block-64 64-Key Butterfly Split-KV FlashGQA D=128 over Heterogeneous B Slots
//   in 5D KV Pool `[128, kv_cap, 2, 5, max_slots]`!
//   Supports BOTH K_block=4 (q_groups=1, q_cnt=4 -> 32 Q rows) AND K_block=6 (q_groups=2, q_cnt=3 -> 24 Q rows)!
//   Total VLM = 64 KiB <= 80 KiB Large-VLM (`small_vlm = 0`), ZERO VRF spills!
//   Tensors (7):
//     0 in0   q_rot        [128, 16, R]                    BF16
//     1 in1   k_cache_pool [128, kv_cap, 2, 5, max_slots]  BF16 (5D!)
//     2 in2   v_cache_pool [128, kv_cap, 2, 5, max_slots]  BF16 (5D!)
//     3 in3   batch_meta   [64, 6]                         I32  (row0=slot_id, row1=pos_start)
//     4 out0  part_o       [128, n_splits, 16, R]          F32
//     5 out1  part_m       [n_splits, 16, R]               F32
//     6 out2  part_l       [n_splits, 16, R]               F32
//   SRFs (7): float scale, int kv_mask, int win_size, int B_cnt, int k_block, int n_splits, int layer_id.
//   Grid: dim 1 = item in [0 .. B_cnt * 2 * q_groups * n_splits).
// =============================================================================
#if (DF2B_OP == 3)

__local__ bfloat128 df2b_sp_q[32];    // 8 KiB
__local__ bfloat128 df2b_sp_kv[64];   // 16 KiB
__local__ float64   df2b_sp_oe[32];   // 8 KiB
__local__ float64   df2b_sp_oo[32];   // 8 KiB
__local__ float64   df2b_sp_m[32];    // 8 KiB
__local__ float64   df2b_sp_l[32];    // 8 KiB
__local__ float64   df2b_sp_p[32];    // 8 KiB
__local__ float64   df2b_sp_oct_a[8]; // 2 KiB
__local__ float64   df2b_sp_oct_b[8]; // 2 KiB  (total 68 KiB <= 80 KiB Large-VLM!)

#define DF2B_SP_EXP2_2(X0, X1, O0, O1) do {                                                             \
    const float64 t0_ = v_f32_max_b((X0) + (float64)127.0f, 0.0f);                                      \
    const float64 t1_ = v_f32_max_b((X1) + (float64)127.0f, 0.0f);                                      \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                             \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                             \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                           \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                           \
    const float64 f2_0_ = f0_ * f0_, f2_1_ = f1_ * f1_;                                                 \
    const float64 q0_0_ = v_f32_mac_b(f0_, 0.693147182f, (float64)1.0f);                                \
    const float64 q0_1_ = v_f32_mac_b(f1_, 0.693147182f, (float64)1.0f);                                \
    const float64 q1_0_ = v_f32_mac_b(f0_, 0.0555036739f, (float64)0.240224212f);                       \
    const float64 q1_1_ = v_f32_mac_b(f1_, 0.0555036739f, (float64)0.240224212f);                       \
    const float64 q2_0_ = v_f32_mac_b(f0_, 0.00133856502f, (float64)0.00966100488f);                    \
    const float64 q2_1_ = v_f32_mac_b(f1_, 0.00133856502f, (float64)0.00966100488f);                    \
    const float64 hi0_ = v_f32_mac_b(q2_0_, f2_0_, q1_0_);                                              \
    const float64 hi1_ = v_f32_mac_b(q2_1_, f2_1_, q1_1_);                                              \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23;                                                       \
    (O0) = v_f32_mac_b(hi0_, f2_0_, q0_0_) * as_float64(b0_);                                           \
    (O1) = v_f32_mac_b(hi1_, f2_1_, q0_1_) * as_float64(b1_);                                           \
} while (0)

#define DF2B_SP_RMAX2(V0, V1, O0, O1) do {                                                              \
    float64 a0_ = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0))); \
    float64 a1_ = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1))); \
    a0_ = v_f32_max_b(a0_, v_f32_mov_dual_group_all_b(a0_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a0_));   \
    a1_ = v_f32_max_b(a1_, v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a1_));   \
    a0_ = v_f32_max_b(a0_, v_f32_mov_group_b(a0_, DM_ALL_MASK, DM_SWAP_GRP, a0_));                      \
    a1_ = v_f32_max_b(a1_, v_f32_mov_group_b(a1_, DM_ALL_MASK, DM_SWAP_GRP, a1_));                      \
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, m4, 0, a0_));                                           \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, m4, 0, a1_));                                           \
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, m2, 0, a0_));                                           \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, m2, 0, a1_));                                           \
    (O0) = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, m1, 0, a0_));                                          \
    (O1) = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, m1, 0, a1_));                                          \
} while (0)

#define DF2B_SP_RSUM2(V0, V1, O0, O1) do {                                                              \
    float64 a0_ = (V0) + v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));    \
    float64 a1_ = (V1) + v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));    \
    a0_ += v_f32_mov_dual_group_all_b(a0_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a0_);                    \
    a1_ += v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a1_);                    \
    a0_ += v_f32_mov_group_b(a0_, DM_ALL_MASK, DM_SWAP_GRP, a0_);                                       \
    a1_ += v_f32_mov_group_b(a1_, DM_ALL_MASK, DM_SWAP_GRP, a1_);                                       \
    a0_ += v_f32_shuffle_b(a0_, m4, 0, a0_);                                                            \
    a1_ += v_f32_shuffle_b(a1_, m4, 0, a1_);                                                            \
    a0_ += v_f32_shuffle_b(a0_, m2, 0, a0_);                                                            \
    a1_ += v_f32_shuffle_b(a1_, m2, 0, a1_);                                                            \
    (O0) = a0_ + v_f32_shuffle_b(a0_, m1, 0, a0_);                                                      \
    (O1) = a1_ + v_f32_shuffle_b(a1_, m1, 0, a1_);                                                      \
} while (0)

static inline float64_pair_t df2b_sp_dot4_2q(const bfloat128 qa, const bfloat128 qb, int kbase) {
    const float128 p0a = v_bf16_mul_acc32_b(qa, df2b_sp_kv[kbase + 0], 0);
    const float128 p0b = v_bf16_mul_acc32_b(qb, df2b_sp_kv[kbase + 0], 0);
    const float128 p1a = v_bf16_mul_acc32_b(qa, df2b_sp_kv[kbase + 1], 0);
    const float128 p1b = v_bf16_mul_acc32_b(qb, df2b_sp_kv[kbase + 1], 0);

    const float64 d0a = p0a.v1 + p0a.v2, d0b = p0b.v1 + p0b.v2;
    const float64 d1a = p1a.v1 + p1a.v2, d1b = p1b.v1 + p1b.v2;
    const float64 a0a = v_f32_mov_dual_group_all_b(d1a, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d0a)
                      + v_f32_mov_dual_group_all_b(d0a, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d1a);
    const float64 a0b = v_f32_mov_dual_group_all_b(d1b, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d0b)
                      + v_f32_mov_dual_group_all_b(d0b, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d1b);

    const float128 p2a = v_bf16_mul_acc32_b(qa, df2b_sp_kv[kbase + 2], 0);
    const float128 p2b = v_bf16_mul_acc32_b(qb, df2b_sp_kv[kbase + 2], 0);
    const float128 p3a = v_bf16_mul_acc32_b(qa, df2b_sp_kv[kbase + 3], 0);
    const float128 p3b = v_bf16_mul_acc32_b(qb, df2b_sp_kv[kbase + 3], 0);

    const float64 d2a = p2a.v1 + p2a.v2, d2b = p2b.v1 + p2b.v2;
    const float64 d3a = p3a.v1 + p3a.v2, d3b = p3b.v1 + p3b.v2;
    const float64 a1a = v_f32_mov_dual_group_all_b(d3a, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d2a)
                      + v_f32_mov_dual_group_all_b(d2a, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d3a);
    const float64 a1b = v_f32_mov_dual_group_all_b(d3b, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d2b)
                      + v_f32_mov_dual_group_all_b(d2b, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d3b);

    float64 ua = v_f32_mov_dual_group_all_b(a0a, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(3, 3, 0, 0), a0a);
    float64 ub = v_f32_mov_dual_group_all_b(a0b, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(3, 3, 0, 0), a0b);
    float64 va = v_f32_mov_dual_group_all_b(a0a, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(3, 3, 0, 0), a0a);
    float64 vb = v_f32_mov_dual_group_all_b(a0b, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(3, 3, 0, 0), a0b);
    ua = v_f32_mov_dual_group_all_b(a1a, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(0, 0, 3, 3), ua);
    ub = v_f32_mov_dual_group_all_b(a1b, DM_ALL_MASK, 0, 2, 0, 2, MkWrA(0, 0, 3, 3), ub);
    va = v_f32_mov_dual_group_all_b(a1a, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(0, 0, 3, 3), va);
    vb = v_f32_mov_dual_group_all_b(a1b, DM_ALL_MASK, 1, 3, 1, 3, MkWrA(0, 0, 3, 3), vb);
    float64_pair_t res = {ua + va, ub + vb};
    return res;
}

static inline float64 df2b_sp_combine_oct(float64 q0, float64 q1, int64 lane_bit3) {
    const float64 t0 = v_f32_sel_eq_i32_b(lane_bit3, 0, q0, q1);
    const float64 t1 = v_f32_sel_eq_i32_b(lane_bit3, 0, q1, q0);
    return t0 + v_f32_mov_group_b(t1, DM_ALL_MASK, DM_SWAP_GRP, t1);
}

static inline float64 df2b_sp_combine_shuf(
    float64 a0, float64 a1, int64 lane_bit, int64 lane_bit3, uchar256 mask)
{
    const float64 t0 = v_f32_sel_eq_i32_b(lane_bit, 0, a0, a1);
    const float64 t1 = v_f32_sel_eq_i32_b(lane_bit, 0, a1, a0);
    const float64 s_g0 = v_f32_shuffle_b(t1, mask, 0, t1);
    const float64 t1_sw = v_f32_mov_group_b(t1, DM_ALL_MASK, DM_SWAP_GRP, t1);
    const float64 s_g1 = v_f32_shuffle_b(t1_sw, mask, 0, t1_sw);
    return t0 + v_f32_sel_eq_i32_b(lane_bit3, 0, s_g0, s_g1);
}

static inline float64 df2b_sp_reduce_oct8(
    const __local__ float64* oct,
    int64 lane_bit3, int64 lane_bit2, int64 lane_bit1, int64 lane_bit0,
    uchar256 m4, uchar256 m2, uchar256 m1)
{
    const float64 h0 = df2b_sp_combine_shuf(oct[0], oct[1], lane_bit2, lane_bit3, m4);
    const float64 h1 = df2b_sp_combine_shuf(oct[2], oct[3], lane_bit2, lane_bit3, m4);
    const float64 h2 = df2b_sp_combine_shuf(oct[4], oct[5], lane_bit2, lane_bit3, m4);
    const float64 h3 = df2b_sp_combine_shuf(oct[6], oct[7], lane_bit2, lane_bit3, m4);
    const float64 v0 = df2b_sp_combine_shuf(h0, h1, lane_bit1, lane_bit3, m2);
    const float64 v1 = df2b_sp_combine_shuf(h2, h3, lane_bit1, lane_bit3, m2);
    return df2b_sp_combine_shuf(v0, v1, lane_bit0, lane_bit3, m1);
}

void main(tensor in0, tensor in1, tensor in2, tensor in3,
          tensor out0, tensor out1, tensor out2,
          float scale, int kv_mask, int win_size,
          int B_cnt, int k_block, int n_splits, int layer_id) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const float log2e = 1.44269504088896341f;
    const float kl = scale * log2e;
    const float64 z0 = 0.0f;
    const float64 neg_m = -1.0e30f;

    const uint64 raw_lid = read_lane_id_4b_b();
    const uint64 lanes8 = raw_lid & 7u;
    const int64 lane_bit3 = as_int64(raw_lid & 8u);
    const int64 lane_bit2 = as_int64(raw_lid & 4u);
    const int64 lane_bit1 = as_int64(raw_lid & 2u);
    const int64 lane_bit0 = as_int64(raw_lid & 1u);
    int64 k_perm = as_int64((raw_lid >> 4) & 3u);
    k_perm = v_i32_sel_eq_i32_b(lane_bit3, 0, k_perm, k_perm + 4);
    k_perm = v_i32_sel_eq_i32_b(lane_bit2, 0, k_perm, k_perm + 8);
    k_perm = v_i32_sel_eq_i32_b(lane_bit1, 0, k_perm, k_perm + 16);
    k_perm = v_i32_sel_eq_i32_b(lane_bit0, 0, k_perm, k_perm + 32);
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    const int q_groups = (k_block == 6) ? 2 : 1;
    const int q_cnt    = (k_block == 6) ? 3 : k_block;  // 2 for K=2, 4 for K=4, 3 for K=6
    const int n_pv_g   = q_cnt << 1;                    // 4, 8, or 6 groups of 4 rows
    const int b_rcp    = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 5, 0, 0, 0}, in3));

    for (int item = start[1]; item < end[1]; ++item) {
        // Interleave slot `b` innermost for heterogeneous ctx_len load balance across 24 TPCs!
        int q_idx = (b_rcp > 0)
            ? (int)(((unsigned int)item * (unsigned int)b_rcp) >> 18)
            : df2b_div_small(item, B_cnt);
        int b = item - q_idx * B_cnt;
        if (b < 0) { q_idx -= 1; b += B_cnt; }
        int qg = 0, kvg = 0, sp = 0;
        if (q_groups == 1) {
            kvg = q_idx & 1;
            sp  = q_idx >> 1;
        } else {
            qg  = q_idx & 1;
            kvg = (q_idx >> 1) & 1;
            sp  = q_idx >> 2;
        }

        const int slot  = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, in3));
        const int pos_L = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 1, 0, 0, 0}, in3));

        const int lj_base = qg * q_cnt;
        const int r_base  = b * k_block + lj_base;
        const int h_base  = kvg << 3;

        int g_beg = pos_L - (win_size - 1);
        if (g_beg < 0) g_beg = 0;
        const int g_end = pos_L + k_block;
        const int g_len = g_end - g_beg;

        const int sp_beg = g_beg + df2b_div_small(g_len * sp, n_splits);
        const int sp_end = g_beg + df2b_div_small(g_len * (sp + 1), n_splits);
        const int sp_len = sp_end - sp_beg;

#pragma nounroll
        for (int qr = 0; qr < q_cnt; ++qr) {
            const int r = r_base + qr;
#pragma nounroll
            for (int h = 0; h < 8; ++h) {
                const int qi = (qr << 3) | h;
                df2b_sp_q[qi]  = v_bf16_ld_tnsr_b((int5){0, h_base + h, r, 0, 0}, in0);
                df2b_sp_oe[qi] = z0;
                df2b_sp_oo[qi] = z0;
                df2b_sp_m[qi]  = neg_m;
                df2b_sp_l[qi]  = z0;
            }
        }

#pragma nounroll
        for (int off = 0; off < sp_len; off += 64) {
            const int t = sp_beg + off;
            int tile_len = sp_len - off;
            if (tile_len > 64) tile_len = 64;
            const int n_blk8 = (tile_len + 7) >> 3;

#pragma nounroll
            for (int bk = 0; bk < n_blk8; ++bk) {
                const int kb = bk << 3;
                if (kb + 8 <= tile_len) {
                    const int tb = t + kb;
                    const bfloat128 k0 = v_bf16_ld_tnsr_b((int5){0, (tb + 0) & kv_mask, kvg, layer_id, slot}, in1);
                    const bfloat128 k1 = v_bf16_ld_tnsr_b((int5){0, (tb + 1) & kv_mask, kvg, layer_id, slot}, in1);
                    const bfloat128 k2 = v_bf16_ld_tnsr_b((int5){0, (tb + 2) & kv_mask, kvg, layer_id, slot}, in1);
                    const bfloat128 k3 = v_bf16_ld_tnsr_b((int5){0, (tb + 3) & kv_mask, kvg, layer_id, slot}, in1);
                    const bfloat128 k4 = v_bf16_ld_tnsr_b((int5){0, (tb + 4) & kv_mask, kvg, layer_id, slot}, in1);
                    const bfloat128 k5 = v_bf16_ld_tnsr_b((int5){0, (tb + 5) & kv_mask, kvg, layer_id, slot}, in1);
                    const bfloat128 k6 = v_bf16_ld_tnsr_b((int5){0, (tb + 6) & kv_mask, kvg, layer_id, slot}, in1);
                    const bfloat128 k7 = v_bf16_ld_tnsr_b((int5){0, (tb + 7) & kv_mask, kvg, layer_id, slot}, in1);
                    df2b_sp_kv[kb + 0] = k0; df2b_sp_kv[kb + 1] = k1; df2b_sp_kv[kb + 2] = k2; df2b_sp_kv[kb + 3] = k3;
                    df2b_sp_kv[kb + 4] = k4; df2b_sp_kv[kb + 5] = k5; df2b_sp_kv[kb + 6] = k6; df2b_sp_kv[kb + 7] = k7;
                } else {
#pragma nounroll
                    for (int jj = 0; jj < 8; ++jj) {
                        const int idx = kb + jj;
                        const int tj = (idx < tile_len) ? (t + idx) : t;
                        df2b_sp_kv[idx] = v_bf16_ld_tnsr_b((int5){0, tj & kv_mask, kvg, layer_id, slot}, in1);
                    }
                }
            }

            const int64 t_vec = (int64)t + k_perm;
#pragma nounroll
            for (int qr = 0; qr < q_cnt; ++qr) {
                const int q_pos = pos_L + lj_base + qr;
                int k_beg_r = q_pos + 1 - win_size;
                if (k_beg_r < 0) k_beg_r = 0;
                const bool64 mask_r = v_i32_cmp_geq_b(t_vec, k_beg_r)
                                    & v_i32_cmp_leq_b(t_vec, q_pos)
                                    & v_i32_cmp_less_b(t_vec, sp_end);

#pragma nounroll
                for (int hg = 0; hg < 4; ++hg) {
                    const int q0 = (qr << 3) | (hg << 1);
                    const bfloat128 bq0 = df2b_sp_q[q0 + 0], bq1 = df2b_sp_q[q0 + 1];

#pragma nounroll
                    for (int bk = 0; bk < 8; ++bk) {
                        if (bk < n_blk8) {
                            const int kb = bk << 3;
                            const float64_pair_t qa = df2b_sp_dot4_2q(bq0, bq1, kb);
                            const float64_pair_t qb = df2b_sp_dot4_2q(bq0, bq1, kb + 4);
                            df2b_sp_oct_a[bk] = df2b_sp_combine_oct(qa.v1, qb.v1, lane_bit3);
                            df2b_sp_oct_b[bk] = df2b_sp_combine_oct(qa.v2, qb.v2, lane_bit3);
                        } else {
                            df2b_sp_oct_a[bk] = z0;
                            df2b_sp_oct_b[bk] = z0;
                        }
                    }
                    float64 s0 = df2b_sp_reduce_oct8(df2b_sp_oct_a, lane_bit3, lane_bit2, lane_bit1, lane_bit0, m4, m2, m1);
                    float64 s1 = df2b_sp_reduce_oct8(df2b_sp_oct_b, lane_bit3, lane_bit2, lane_bit1, lane_bit0, m4, m2, m1);

                    s0 = v_f32_mov_vb(s0 * kl, 0, neg_m, mask_r, 0);
                    s1 = v_f32_mov_vb(s1 * kl, 0, neg_m, mask_r, 0);

                    float64 mb0, mb1;
                    DF2B_SP_RMAX2(s0, s1, mb0, mb1);

                    const float64 om0 = df2b_sp_m[q0 + 0], om1 = df2b_sp_m[q0 + 1];
                    const float64 nm0 = v_f32_max_b(om0, mb0), nm1 = v_f32_max_b(om1, mb1);
                    df2b_sp_m[q0 + 0] = nm0; df2b_sp_m[q0 + 1] = nm1;

                    float64 a0, a1;
                    DF2B_SP_EXP2_2(om0 - nm0, om1 - nm1, a0, a1);

                    float64 p0, p1;
                    DF2B_SP_EXP2_2(s0 - nm0, s1 - nm1, p0, p1);
                    p0 = v_f32_mov_vb(p0, 0, z0, mask_r, 0);
                    p1 = v_f32_mov_vb(p1, 0, z0, mask_r, 0);

                    df2b_sp_p[q0 + 0] = p0; df2b_sp_p[q0 + 1] = p1;

                    float64 lb0, lb1;
                    DF2B_SP_RSUM2(p0, p1, lb0, lb1);
                    df2b_sp_l[q0 + 0] = v_f32_mac_b(df2b_sp_l[q0 + 0], a0, lb0);
                    df2b_sp_l[q0 + 1] = v_f32_mac_b(df2b_sp_l[q0 + 1], a1, lb1);

                    df2b_sp_oe[q0 + 0] *= a0; df2b_sp_oo[q0 + 0] *= a0;
                    df2b_sp_oe[q0 + 1] *= a1; df2b_sp_oo[q0 + 1] *= a1;
                }
            }

#pragma nounroll
            for (int bk = 0; bk < 8; ++bk) {
                const int kb = bk << 3;
                const int kv_base = ((bk & 1) << 2) | (bk >> 1);
                if (tile_len == 64) {
                    const int tb = t + kv_base;
                    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0, (tb +  0) & kv_mask, kvg, layer_id, slot}, in2);
                    const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){0, (tb + 32) & kv_mask, kvg, layer_id, slot}, in2);
                    const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){0, (tb + 16) & kv_mask, kvg, layer_id, slot}, in2);
                    const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){0, (tb + 48) & kv_mask, kvg, layer_id, slot}, in2);
                    const bfloat128 v4 = v_bf16_ld_tnsr_b((int5){0, (tb +  8) & kv_mask, kvg, layer_id, slot}, in2);
                    const bfloat128 v5 = v_bf16_ld_tnsr_b((int5){0, (tb + 40) & kv_mask, kvg, layer_id, slot}, in2);
                    const bfloat128 v6 = v_bf16_ld_tnsr_b((int5){0, (tb + 24) & kv_mask, kvg, layer_id, slot}, in2);
                    const bfloat128 v7 = v_bf16_ld_tnsr_b((int5){0, (tb + 56) & kv_mask, kvg, layer_id, slot}, in2);
                    df2b_sp_kv[kb + 0] = v0; df2b_sp_kv[kb + 1] = v1; df2b_sp_kv[kb + 2] = v2; df2b_sp_kv[kb + 3] = v3;
                    df2b_sp_kv[kb + 4] = v4; df2b_sp_kv[kb + 5] = v5; df2b_sp_kv[kb + 6] = v6; df2b_sp_kv[kb + 7] = v7;
                } else {
                    const int o0 = kv_base +  0, o1 = kv_base + 32, o2 = kv_base + 16, o3 = kv_base + 48;
                    const int o4 = kv_base +  8, o5 = kv_base + 40, o6 = kv_base + 24, o7 = kv_base + 56;
                    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0, ((o0 < tile_len) ? (t + o0) : t) & kv_mask, kvg, layer_id, slot}, in2);
                    const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){0, ((o1 < tile_len) ? (t + o1) : t) & kv_mask, kvg, layer_id, slot}, in2);
                    const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){0, ((o2 < tile_len) ? (t + o2) : t) & kv_mask, kvg, layer_id, slot}, in2);
                    const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){0, ((o3 < tile_len) ? (t + o3) : t) & kv_mask, kvg, layer_id, slot}, in2);
                    const bfloat128 v4 = v_bf16_ld_tnsr_b((int5){0, ((o4 < tile_len) ? (t + o4) : t) & kv_mask, kvg, layer_id, slot}, in2);
                    const bfloat128 v5 = v_bf16_ld_tnsr_b((int5){0, ((o5 < tile_len) ? (t + o5) : t) & kv_mask, kvg, layer_id, slot}, in2);
                    const bfloat128 v6 = v_bf16_ld_tnsr_b((int5){0, ((o6 < tile_len) ? (t + o6) : t) & kv_mask, kvg, layer_id, slot}, in2);
                    const bfloat128 v7 = v_bf16_ld_tnsr_b((int5){0, ((o7 < tile_len) ? (t + o7) : t) & kv_mask, kvg, layer_id, slot}, in2);
                    df2b_sp_kv[kb + 0] = v0; df2b_sp_kv[kb + 1] = v1; df2b_sp_kv[kb + 2] = v2; df2b_sp_kv[kb + 3] = v3;
                    df2b_sp_kv[kb + 4] = v4; df2b_sp_kv[kb + 5] = v5; df2b_sp_kv[kb + 6] = v6; df2b_sp_kv[kb + 7] = v7;
                }
            }

#pragma nounroll
            for (int g = 0; g < n_pv_g; ++g) {
                const int q0 = g << 2;
                float64 oe0 = df2b_sp_oe[q0 + 0], oo0 = df2b_sp_oo[q0 + 0];
                float64 oe1 = df2b_sp_oe[q0 + 1], oo1 = df2b_sp_oo[q0 + 1];
                float64 oe2 = df2b_sp_oe[q0 + 2], oo2 = df2b_sp_oo[q0 + 2];
                float64 oe3 = df2b_sp_oe[q0 + 3], oo3 = df2b_sp_oo[q0 + 3];
                float64 p0 = df2b_sp_p[q0 + 0], p1 = df2b_sp_p[q0 + 1];
                float64 p2 = df2b_sp_p[q0 + 2], p3 = df2b_sp_p[q0 + 3];

#pragma nounroll
                for (int dg = 0; dg < 4; ++dg) {
                    const int kbase = dg << 4;
                    const float64 d0 = v_f32_mov_dual_group_all_b(p0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, p0);
                    const float64 d1 = v_f32_mov_dual_group_all_b(p1, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, p1);
                    const float64 d2 = v_f32_mov_dual_group_all_b(p2, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, p2);
                    const float64 d3 = v_f32_mov_dual_group_all_b(p3, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, p3);
                    const float64 s0 = v_f32_mov_group_b(d0, DM_ALL_MASK, DM_SWAP_GRP, d0);
                    const float64 s1 = v_f32_mov_group_b(d1, DM_ALL_MASK, DM_SWAP_GRP, d1);
                    const float64 s2 = v_f32_mov_group_b(d2, DM_ALL_MASK, DM_SWAP_GRP, d2);
                    const float64 s3 = v_f32_mov_group_b(d3, DM_ALL_MASK, DM_SWAP_GRP, d3);
                    p0 = v_f32_mov_dual_group_all_b(p0, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, p0);
                    p1 = v_f32_mov_dual_group_all_b(p1, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, p1);
                    p2 = v_f32_mov_dual_group_all_b(p2, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, p2);
                    p3 = v_f32_mov_dual_group_all_b(p3, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, p3);

                    float64 lo0 = v_f32_sel_eq_i32_b(lane_bit3, 0, d0, s0);
                    float64 lo1 = v_f32_sel_eq_i32_b(lane_bit3, 0, d1, s1);
                    float64 lo2 = v_f32_sel_eq_i32_b(lane_bit3, 0, d2, s2);
                    float64 lo3 = v_f32_sel_eq_i32_b(lane_bit3, 0, d3, s3);
                    const float64 hi0 = v_f32_sel_eq_i32_b(lane_bit3, 0, s0, d0);
                    const float64 hi1 = v_f32_sel_eq_i32_b(lane_bit3, 0, s1, d1);
                    const float64 hi2 = v_f32_sel_eq_i32_b(lane_bit3, 0, s2, d2);
                    const float64 hi3 = v_f32_sel_eq_i32_b(lane_bit3, 0, s3, d3);

#pragma nounroll
                    for (int h8 = 0; h8 < 2; ++h8) {
                        const int kb8 = kbase + (h8 << 3);
                        if (tile_len > 32) {
#pragma nounroll
                            for (int ll = 0; ll < 8; ll += 2) {
                                const float64_pair_t va = v_convert_bf16_to_f32_all_b(df2b_sp_kv[kb8 + ll]);
                                const float64_pair_t vb = v_convert_bf16_to_f32_all_b(df2b_sp_kv[kb8 + ll + 1]);
                                const uchar256 bja = (unsigned char)(0x80u | (unsigned int)ll);
                                const uchar256 bjb = (unsigned char)(0x80u | (unsigned int)(ll + 1));
                                const float64 w0a = v_f32_shuffle_b(lo0, bja, 0, lo0);
                                const float64 w1a = v_f32_shuffle_b(lo1, bja, 0, lo1);
                                const float64 w2a = v_f32_shuffle_b(lo2, bja, 0, lo2);
                                const float64 w3a = v_f32_shuffle_b(lo3, bja, 0, lo3);
                                oe0 = v_f32_mac_b(w0a, va.v1, oe0); oo0 = v_f32_mac_b(w0a, va.v2, oo0);
                                oe1 = v_f32_mac_b(w1a, va.v1, oe1); oo1 = v_f32_mac_b(w1a, va.v2, oo1);
                                oe2 = v_f32_mac_b(w2a, va.v1, oe2); oo2 = v_f32_mac_b(w2a, va.v2, oo2);
                                oe3 = v_f32_mac_b(w3a, va.v1, oe3); oo3 = v_f32_mac_b(w3a, va.v2, oo3);
                                const float64 w0b = v_f32_shuffle_b(lo0, bjb, 0, lo0);
                                const float64 w1b = v_f32_shuffle_b(lo1, bjb, 0, lo1);
                                const float64 w2b = v_f32_shuffle_b(lo2, bjb, 0, lo2);
                                const float64 w3b = v_f32_shuffle_b(lo3, bjb, 0, lo3);
                                oe0 = v_f32_mac_b(w0b, vb.v1, oe0); oo0 = v_f32_mac_b(w0b, vb.v2, oo0);
                                oe1 = v_f32_mac_b(w1b, vb.v1, oe1); oo1 = v_f32_mac_b(w1b, vb.v2, oo1);
                                oe2 = v_f32_mac_b(w2b, vb.v1, oe2); oo2 = v_f32_mac_b(w2b, vb.v2, oo2);
                                oe3 = v_f32_mac_b(w3b, vb.v1, oe3); oo3 = v_f32_mac_b(w3b, vb.v2, oo3);
                            }
                        } else {
#pragma nounroll
                            for (int ll = 0; ll < 8; ll += 2) {
                                const float64_pair_t va = v_convert_bf16_to_f32_all_b(df2b_sp_kv[kb8 + ll]);
                                const uchar256 bja = (unsigned char)(0x80u | (unsigned int)ll);
                                const float64 w0a = v_f32_shuffle_b(lo0, bja, 0, lo0);
                                const float64 w1a = v_f32_shuffle_b(lo1, bja, 0, lo1);
                                const float64 w2a = v_f32_shuffle_b(lo2, bja, 0, lo2);
                                const float64 w3a = v_f32_shuffle_b(lo3, bja, 0, lo3);
                                oe0 = v_f32_mac_b(w0a, va.v1, oe0); oo0 = v_f32_mac_b(w0a, va.v2, oo0);
                                oe1 = v_f32_mac_b(w1a, va.v1, oe1); oo1 = v_f32_mac_b(w1a, va.v2, oo1);
                                oe2 = v_f32_mac_b(w2a, va.v1, oe2); oo2 = v_f32_mac_b(w2a, va.v2, oo2);
                                oe3 = v_f32_mac_b(w3a, va.v1, oe3); oo3 = v_f32_mac_b(w3a, va.v2, oo3);
                            }
                        }
                        lo0 = hi0; lo1 = hi1; lo2 = hi2; lo3 = hi3;
                    }
                }

                df2b_sp_oe[q0 + 0] = oe0; df2b_sp_oo[q0 + 0] = oo0;
                df2b_sp_oe[q0 + 1] = oe1; df2b_sp_oo[q0 + 1] = oo1;
                df2b_sp_oe[q0 + 2] = oe2; df2b_sp_oo[q0 + 2] = oo2;
                df2b_sp_oe[q0 + 3] = oe3; df2b_sp_oo[q0 + 3] = oo3;
            }
        }

#pragma nounroll
        for (int qr = 0; qr < q_cnt; ++qr) {
            const int r = r_base + qr;
#pragma nounroll
            for (int h = 0; h < 8; ++h) {
                const int qi = (qr << 3) | h;
                const int ha = h_base + h;
                v_f32_st_tnsr((int5){0,  sp, ha, r, 0}, out0, df2b_sp_oe[qi]);
                v_f32_st_tnsr((int5){64, sp, ha, r, 0}, out0, df2b_sp_oo[qi]);
                v_f32_st_tnsr_partial((int5){sp, ha, r, 0, 0}, out1, df2b_sp_m[qi], 0, 0);
                v_f32_st_tnsr_partial((int5){sp, ha, r, 0, 0}, out2, df2b_sp_l[qi], 0, 0);
            }
        }
    }
}

#endif  // DF2B_OP == 3

// =============================================================================
// DF2B_OP == 4: df2_batch_attn_merge
//   24-TPC exact LSE merge across `n_splits` (<= 8) for arbitrary R rows -> [2048, R] BF16!
//   Tensors (4):
//     0 in0   part_o  [128, n_splits, 16, R] F32
//     1 in1   part_m  [n_splits, 16, R]      F32
//     2 in2   part_l  [n_splits, 16, R]      F32
//     3 out0  o_bf16  [2048, R]              BF16
//   SRFs (1): int n_splits.
//   Grid: dim 1 = item in [0 .. 2 * R)  (r = item >> 1, kvg = item & 1).
// =============================================================================
#if (DF2B_OP == 4)

static inline float64 df2b_mg_exp2(float64 x) {
    const float64 t = v_f32_max_b(x + (float64)127.0f, 0.0f);
    const int64 n = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f = t - v_convert_i32_to_f32_b(n, 0);
    const float64 f2 = f * f;
    const float64 q0 = v_f32_mac_b(f, 0.693147182f, (float64)1.0f);
    const float64 q1 = v_f32_mac_b(f, 0.0555036739f, (float64)0.240224212f);
    const float64 q2 = v_f32_mac_b(f, 0.00133856502f, (float64)0.00966100488f);
    const float64 hi = v_f32_mac_b(q2, f2, q1);
    const int64 b = n << 23;
    return v_f32_mac_b(hi, f2, q0) * as_float64(b);
}

void main(tensor in0, tensor in1, tensor in2, tensor out0, int n_splits) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const float64 z0 = 0.0f;
    const float64 neg_m = -1.0e30f;
    const uint64 raw_lid = read_lane_id_4b_b();
    const int64 lane64 = as_int64(raw_lid);
    const int64 lane_bit3 = as_int64(raw_lid & 8u);
    const bool64 valid_sp = v_i32_cmp_less_b(lane64, n_splits);

    for (int item = start[1]; item < end[1]; ++item) {
        const int r   = item >> 1;
        const int kvg = item & 1;
        const int h_base = kvg << 3;

#pragma nounroll
        for (int h = 0; h < 8; ++h) {
            const int ha = h_base + h;
            const float64 m_raw = v_f32_ld_tnsr_partial_b((int5){0, ha, r, 0, 0}, in1, n_splits - 1, 0, 0, neg_m);
            const float64 l_raw = v_f32_ld_tnsr_partial_b((int5){0, ha, r, 0, 0}, in2, n_splits - 1, 0, 0, z0);
            const float64 lv = v_f32_mov_vb(l_raw, 0, z0,    valid_sp, 0);
            const float64 mv = v_f32_sel_grt_f32_b(lv, z0, v_f32_mov_vb(m_raw, 0, neg_m, valid_sp, 0), neg_m);

            const float64 mmax = dm_row_max(mv);
            const float64 w_raw = df2b_mg_exp2(mv - mmax);
            const float64 wv = v_f32_sel_grt_f32_b(lv, z0, w_raw, z0);
            const float64 l_tot = dm_row_sum(lv * wv);
            const float64 inv_l = dm_rcp(v_f32_max_b(l_tot, 1.0e-30f));

            const float64 wd = v_f32_mov_dual_group_all_b(wv, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, wv);
            const float64 w_rep = v_f32_sel_eq_i32_b(lane_bit3, 0, wd, v_f32_mov_group_b(wd, DM_ALL_MASK, DM_SWAP_GRP, wd));

            float64 oe = z0, oo = z0;
#pragma nounroll
            for (int sp = 0; sp < n_splits; ++sp) {
                const uchar256 bj = (unsigned char)(0x80u | (unsigned int)sp);
                const float64 ws = v_f32_shuffle_b(w_rep, bj, 0, w_rep);
                oe = v_f32_mac_b(ws, v_f32_ld_tnsr_b((int5){0,  sp, ha, r, 0}, in0), oe);
                oo = v_f32_mac_b(ws, v_f32_ld_tnsr_b((int5){64, sp, ha, r, 0}, in0), oo);
            }
            const bfloat128 ob = v_convert_f32_to_bf16_all_b((float64_pair_t){oe * inv_l, oo * inv_l});
            v_bf16_st_tnsr((int5){ha << 7, r, 0, 0, 0}, out0, ob);
        }
    }
}

#endif  // DF2B_OP == 4

// =============================================================================
// DF2B_OP == 5: df2_batch_tap_gather
//   24-TPC gather of N_ing accepted Tap-A rows [10240] BF16 from HBM -> contiguous SRAM [10240, R_ing].
//   Pads rows [N_ing .. R_ing - 1] with exact 0.0f so fc + rmsnorm never see NaN/Inf.
//   Tensors (3):
//     0 in0   tap_hbm    [10240, max_rows] BF16 (HBM)
//     1 in1   batch_meta [64, 6]           I32  (PCIe: row2=ing_src_row, row5[0]=n_valid)
//     2 out0  tap_sram   [10240, R_ing]    BF16 (SRAM)
//   SRFs (0).
//   Grid: dim 1 = item in [0 .. 4 * R_ing) (r = item >> 2, slice = item & 3 -> 2560 BF16 / item!).
// =============================================================================
#if (DF2B_OP == 5)

void main(tensor in0, tensor in1, tensor out0) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const int n_valid = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 5, 0, 0, 0}, in1));
    const bfloat128 z_bf = (bfloat128)0;

    for (int item = start[1]; item < end[1]; ++item) {
        const int r      = item >> 2;
        const int sl     = item & 3;
        const int c_base = sl * 2560;
        if (r < n_valid) {
            const int src_r = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 2, 0, 0, 0}, in1));
#pragma nounroll
            for (int c = 0; c < 2560; c += 512) {
                const int cb = c_base + c;
                const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){cb +   0, src_r, 0, 0, 0}, in0);
                const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){cb + 128, src_r, 0, 0, 0}, in0);
                const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){cb + 256, src_r, 0, 0, 0}, in0);
                const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){cb + 384, src_r, 0, 0, 0}, in0);
                v_bf16_st_tnsr((int5){cb +   0, r, 0, 0, 0}, out0, v0);
                v_bf16_st_tnsr((int5){cb + 128, r, 0, 0, 0}, out0, v1);
                v_bf16_st_tnsr((int5){cb + 256, r, 0, 0, 0}, out0, v2);
                v_bf16_st_tnsr((int5){cb + 384, r, 0, 0, 0}, out0, v3);
            }
        } else {
#pragma nounroll
            for (int c = 0; c < 2560; c += 512) {
                const int cb = c_base + c;
                v_bf16_st_tnsr((int5){cb +   0, r, 0, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){cb + 128, r, 0, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){cb + 256, r, 0, 0, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){cb + 384, r, 0, 0, 0}, out0, z_bf);
            }
        }
    }
}

#endif  // DF2B_OP == 5

// =============================================================================
// DF2B_OP == 6: df2_batch_ingest_knorm_5l
//   24-TPC fused 5-layer K-norm + NeoX-128 RoPE + 5D KV pool scatter across N_ing accepted tokens!
//   Skips padding rows (r >= n_valid) so slots are NEVER corrupted.
//   Tensors (7):
//     0 in0   ctx_kv_5l    [2560, R_ing]                   BF16
//     1 in1   k_norm_5l    [128, 5]                        F32
//     2 in2   cos_tab      [64, max_pos]                   F32
//     3 in3   sin_tab      [64, max_pos]                   F32
//     4 in4   batch_meta   [64, 6]                         I32  (row3=ing_slot, row4=ing_pos, row5[0]=n_valid)
//     5 out0  k_cache_pool [128, kv_cap, 2, 5, max_slots]  BF16 (5D!)
//     6 out1  v_cache_pool [128, kv_cap, 2, 5, max_slots]  BF16 (5D!)
//   SRFs (2): float eps, int kv_mask.
//   Grid: dim 1 = item in [0 .. 8 * R_ing) (r = item >> 3, l = item & 7; skip l >= 5 || r >= n_valid).
// =============================================================================
#if (DF2B_OP == 6)

void main(tensor in0, tensor in1, tensor in2, tensor in3, tensor in4,
          tensor out0, tensor out1, float eps, int kv_mask) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const int max_pos = get_dim_size(in2, 1);
    const int n_valid = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 5, 0, 0, 0}, in4));

#pragma nounroll
    for (int item = start[1]; item < end[1]; ++item) {
        const int r = item >> 3;
        const int l = item & 7;
        if (l >= 5 || r >= n_valid) continue;

        const int slot = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 3, 0, 0, 0}, in4));
        const int pos  = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 4, 0, 0, 0}, in4));
        const int p    = ((unsigned int)pos < (unsigned int)max_pos) ? pos : 0;
        const int sl   = pos & kv_mask;

        const float64 kw_lo = v_f32_ld_tnsr_b((int5){0,  l, 0, 0, 0}, in1);
        const float64 kw_hi = v_f32_ld_tnsr_b((int5){64, l, 0, 0, 0}, in1);
        const float64 cos64 = v_f32_ld_tnsr_b((int5){0, p, 0, 0, 0}, in2);
        const float64 sin64 = v_f32_ld_tnsr_b((int5){0, p, 0, 0, 0}, in3);
        const int col_base  = l << 9;

        const bfloat128 k0 = df2b_norm_rope_d128(v_bf16_ld_tnsr_b((int5){col_base,       r, 0, 0, 0}, in0), kw_lo, kw_hi, cos64, sin64, eps);
        const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){col_base + 256, r, 0, 0, 0}, in0);
        const bfloat128 k1 = df2b_norm_rope_d128(v_bf16_ld_tnsr_b((int5){col_base + 128, r, 0, 0, 0}, in0), kw_lo, kw_hi, cos64, sin64, eps);
        const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){col_base + 384, r, 0, 0, 0}, in0);
        v_bf16_st_tnsr((int5){0, sl, 0, l, slot}, out0, k0);
        v_bf16_st_tnsr((int5){0, sl, 0, l, slot}, out1, v0);
        v_bf16_st_tnsr((int5){0, sl, 1, l, slot}, out0, k1);
        v_bf16_st_tnsr((int5){0, sl, 1, l, slot}, out1, v1);
    }
}

#endif  // DF2B_OP == 6

// =============================================================================
// DF2B_OP == 7: df2_batch_vocab_top16
//   24-TPC 8-tile Radix-2 + hardware ST_TNSR_SQZ exact top-16 for batched Rd <= 40 rows!
//   Supports n_parts in {1, 2, 3, 4} on V=31040 (243 vectors <= 248 -> 62 KiB Large-VLM!),
//   covering ALL 31040 columns per slice including the trailing 64-element half-vector!
//   Tensors (4):
//     Stage 0: in0=logits [V, Rd] BF16, in1=dummy, out0=pvals [16, P, Rd] F32, out1=pidx [16, P, Rd] I32
//     Stage 1: in0=pvals [M, Rd] F32, in1=pidx [M, Rd] I32, out0=vals [16, Rd] F32, out1=idx [16, Rd] I32
//   SRFs (4): int stage, int n_parts, int vocab_offset, int part_base.
// =============================================================================
#if (DF2B_OP == 7)

#define DF2B_TOPK_MAX_VECS 248
__local__ ushort128 df2b_tk_u[DF2B_TOPK_MAX_VECS];  // 62 KiB <= 80 KiB Large-VLM!

static inline ushort128 df2b_tk_bcast_u16(uint64 v) {
    const uint64 d = v | (v << 16);
    return *((const ushort128*)&d);
}

static inline int64 df2b_tk_sum_i32(int64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
    v += v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, 0);
    v += v_i32_shuffle_b(v, m4, 0, 0);
    v += v_i32_shuffle_b(v, m2, 0, 0);
    v += v_i32_shuffle_b(v, m1, 0, 0);
    return v;
}

static inline int64 df2b_tk_sum16(short128 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    const int128 wide = convert_short128_to_int128(v, 0);
    return df2b_tk_sum_i32(wide.v1 + wide.v2, m4, m2, m1);
}

#define DF2B_TK_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                          \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                              \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define DF2B_TK_SHUF_U16(X, MAP)                                                                            \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define DF2B_TK_EXACT_TAKE2(IGTA, IEQA, IGTB, IEQB, TKA, TKB) do {                                          \
    const ushort128 eqca_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQA), 0);                                 \
    const ushort128 eqcb_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQB), 0);                                 \
    ushort128 psa_ = eqca_, psb_ = eqcb_;                                                                   \
    const ushort128 sa2_  = DF2B_TK_SHUF_U16(psa_, sh_r2);                                                  \
    const ushort128 sb2_  = DF2B_TK_SHUF_U16(psb_, sh_r2);                                                  \
    psa_ = v_u16_add_vb(psa_, sa2_,  0, psa_, p_ge1, 0);                                                    \
    psb_ = v_u16_add_vb(psb_, sb2_,  0, psb_, p_ge1, 0);                                                    \
    const ushort128 sa4_  = DF2B_TK_SHUF_U16(psa_, sh_r4);                                                  \
    const ushort128 sb4_  = DF2B_TK_SHUF_U16(psb_, sh_r4);                                                  \
    psa_ = v_u16_add_vb(psa_, sa4_,  0, psa_, p_ge2, 0);                                                    \
    psb_ = v_u16_add_vb(psb_, sb4_,  0, psb_, p_ge2, 0);                                                    \
    const ushort128 sa8_  = DF2B_TK_SHUF_U16(psa_, sh_r8);                                                  \
    const ushort128 sb8_  = DF2B_TK_SHUF_U16(psb_, sh_r8);                                                  \
    psa_ = v_u16_add_vb(psa_, sa8_,  0, psa_, p_ge4, 0);                                                    \
    psb_ = v_u16_add_vb(psb_, sb8_,  0, psb_, p_ge4, 0);                                                    \
    const ushort128 sa16_ = DF2B_TK_SHUF_U16(psa_, sh_r16);                                                 \
    const ushort128 sb16_ = DF2B_TK_SHUF_U16(psb_, sh_r16);                                                 \
    psa_ = v_u16_add_vb(psa_, sa16_, 0, psa_, p_ge8, 0);                                                    \
    psb_ = v_u16_add_vb(psb_, sb16_, 0, psb_, p_ge8, 0);                                                    \
    const ushort128 gtota_ = DF2B_TK_SHUF_U16(psa_, sh_bcast15);                                            \
    const ushort128 gtotb_ = DF2B_TK_SHUF_U16(psb_, sh_bcast15);                                            \
    const ushort128 gswa_ = v_u16_mov_group_b(gtota_, DM_ALL_MASK, DM_SWAP_GRP, 0);                         \
    const ushort128 gswb_ = v_u16_mov_group_b(gtotb_, DM_ALL_MASK, DM_SWAP_GRP, 0);                         \
    psa_ = v_u16_add_vb(psa_, gswa_, 0, psa_, is_g0, 1);                                                    \
    psb_ = v_u16_add_vb(psb_, gswb_, 0, psb_, is_g0, 1);                                                    \
    ushort128 dgta_ = gtota_ + gswa_;                                                                       \
    ushort128 dgtb_ = gtotb_ + gswb_;                                                                       \
    dgta_ += DF2B_TK_DG_U16(dgta_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                     \
    dgtb_ += DF2B_TK_DG_U16(dgtb_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                     \
    dgta_ += DF2B_TK_DG_U16(dgta_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                     \
    dgtb_ += DF2B_TK_DG_U16(dgtb_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                     \
    psa_ += DF2B_TK_DG_U16(dgta_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                      \
    psb_ += DF2B_TK_DG_U16(dgtb_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                      \
    const ushort128 pseqa_ = psa_ - eqca_;                                                                  \
    const ushort128 pseqb_ = psb_ - eqcb_;                                                                  \
    const ushort128 toteqa_ = DF2B_TK_DG_U16(dgta_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                    \
    const ushort128 toteqb_ = DF2B_TK_DG_U16(dgtb_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                    \
    (TKA) = (IGTA) | ((IEQA) & v_u16_cmp_less_b(pseqa_, rem_eq_v));                                         \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteqa_, rem_eq_v - toteqa_, z16);                             \
    (TKB) = (IGTB) | ((IEQB) & v_u16_cmp_less_b(pseqb_, rem_eq_v));                                         \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteqb_, rem_eq_v - toteqb_, z16);                             \
} while (0)

static inline int df2b_tk_div_parts(int x, int parts) {
    const unsigned int ux = (unsigned int)x;
    if (parts == 1) return x;
    if (parts == 2) return (int)(ux >> 1);
    if (parts == 3) return (int)((ux * 21846u) >> 16);
    if (parts == 4) return (int)(ux >> 2);
    return (int)(ux >> 2);
}

void main(tensor in0, tensor in1, tensor out0, tensor out1,
          int stage, int n_parts, int vocab_offset, int part_base) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const float64 v_ninf = as_float64((int64)0xff800000);
    const int64 v_imax = (int64)0x7fffffff;
    const uint64 u_lanes = read_lane_id_4b_b();
    const int64 lane64 = as_int64(u_lanes);

    if (stage == 0) {
        const int V = get_dim_size(in0, 0);
        const int parts = (n_parts > 1) ? n_parts : 1;
        const int n_vecs_tot = (V + 127) >> 7;  // 243 for V=31040 (exact full vocab!)

        const uint64 l8 = u_lanes & 7u;
        const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 m4 = *((const uchar256*)&c4_u);
        const uchar256 m2 = *((const uchar256*)&c2_u);
        const uchar256 m1 = *((const uchar256*)&c1_u);

        const uchar256 lane_1b = read_lane_id_1b_b();
        const ushort128 lane_u16 = read_lane_id_2b_b();
        const uchar256 grp_b = (lane_1b & (unsigned char)32u) | (unsigned char)0x80u;
        const ushort128 lane16_u16 = lane_u16 & (unsigned short)15u;
        const bool128 is_g0 = v_u16_cmp_eq_b(lane_u16 & (unsigned short)16u, (unsigned short)0u);
        const bool128 p_ge1 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)1u);
        const bool128 p_ge2 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)2u);
        const bool128 p_ge4 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)4u);
        const bool128 p_ge8 = v_u16_cmp_geq_b(lane16_u16, (unsigned short)8u);
        const uchar256 sh_r2  = grp_b | ((lane_1b - (unsigned char)2u)  & (unsigned char)31u);
        const uchar256 sh_r4  = grp_b | ((lane_1b - (unsigned char)4u)  & (unsigned char)31u);
        const uchar256 sh_r8  = grp_b | ((lane_1b - (unsigned char)8u)  & (unsigned char)31u);
        const uchar256 sh_r16 = grp_b | ((lane_1b - (unsigned char)16u) & (unsigned char)31u);
        const uchar256 sh_bcast15 = grp_b | ((unsigned char)30u + (lane_1b & (unsigned char)1u));
        const ushort128 z16 = (ushort128)0u;
        const ushort128 bf_ninf_u16 = (ushort128)0xff80u;
        const ushort128 tr1_14 = (ushort128)0x4000u;
        const ushort128 tr2_14 = (ushort128)0x8000u;
        const ushort128 tr3_14 = (ushort128)0xc000u;
        int sqz_pair = 0;

        for (int item = start[1]; item < end[1]; ++item) {
            const int r    = df2b_tk_div_parts(item, parts);
            const int part = item - r * parts;

            const int v_beg = df2b_tk_div_parts(n_vecs_tot * part, parts);
            const int v_end = df2b_tk_div_parts(n_vecs_tot * (part + 1), parts);
            const int v_cnt = v_end - v_beg;
            const int c_base = v_beg << 7;

            short128 f1a = 0, f2a = 0, f3a = 0, f1b = 0, f2b = 0, f3b = 0;
            const int v_full = ((c_base + (v_cnt << 7)) > V) ? (v_cnt - 1) : v_cnt;
            int t = 0;
#pragma loop_unroll(1)
            for (; t + 1 < v_full; t += 2) {
                const bfloat128 lb0 = v_bf16_ld_tnsr_b((int5){c_base + (t << 7),       r, 0, 0, 0}, in0);
                const bfloat128 lb1 = v_bf16_ld_tnsr_b((int5){c_base + ((t + 1) << 7), r, 0, 0, 0}, in0);
                const ushort128 raw0a = *((const ushort128*)&lb0);
                const ushort128 raw1a = *((const ushort128*)&lb1);
                const ushort128 r0 = v_u16_sel_eq_u16_b(raw0a, (unsigned short)0x8000u, z16, raw0a);
                const ushort128 r1 = v_u16_sel_eq_u16_b(raw1a, (unsigned short)0x8000u, z16, raw1a);
                const ushort128 u0 = r0 ^ v_u16_sel_less_u16_b(r0, (unsigned short)0x8000u, (ushort128)0x8000u, (ushort128)0xffffu);
                const ushort128 u1 = r1 ^ v_u16_sel_less_u16_b(r1, (unsigned short)0x8000u, (ushort128)0x8000u, (ushort128)0xffffu);
                df2b_tk_u[t + 0] = u0;
                df2b_tk_u[t + 1] = u1;
                f1a = v_i16_add_vb(f1a, 1, 0, f1a, v_u16_cmp_geq_b(u0, tr1_14), 0);
                f2a = v_i16_add_vb(f2a, 1, 0, f2a, v_u16_cmp_geq_b(u0, tr2_14), 0);
                f3a = v_i16_add_vb(f3a, 1, 0, f3a, v_u16_cmp_geq_b(u0, tr3_14), 0);
                f1b = v_i16_add_vb(f1b, 1, 0, f1b, v_u16_cmp_geq_b(u1, tr1_14), 0);
                f2b = v_i16_add_vb(f2b, 1, 0, f2b, v_u16_cmp_geq_b(u1, tr2_14), 0);
                f3b = v_i16_add_vb(f3b, 1, 0, f3b, v_u16_cmp_geq_b(u1, tr3_14), 0);
            }
            if (t < v_full) {
                const bfloat128 lb0 = v_bf16_ld_tnsr_b((int5){c_base + (t << 7), r, 0, 0, 0}, in0);
                const ushort128 raw0a = *((const ushort128*)&lb0);
                const ushort128 r0 = v_u16_sel_eq_u16_b(raw0a, (unsigned short)0x8000u, z16, raw0a);
                const ushort128 u0 = r0 ^ v_u16_sel_less_u16_b(r0, (unsigned short)0x8000u, (ushort128)0x8000u, (ushort128)0xffffu);
                df2b_tk_u[t] = u0;
                f1a = v_i16_add_vb(f1a, 1, 0, f1a, v_u16_cmp_geq_b(u0, tr1_14), 0);
                f2a = v_i16_add_vb(f2a, 1, 0, f2a, v_u16_cmp_geq_b(u0, tr2_14), 0);
                f3a = v_i16_add_vb(f3a, 1, 0, f3a, v_u16_cmp_geq_b(u0, tr3_14), 0);
                ++t;
            }
            // Exact partial tail vector (e.g., cols 30976..31039 -> 64 valid + 64 masked to -inf!)
            if (v_full < v_cnt) {
                const int col_tail = c_base + (v_full << 7);
                const int rem_tail = V - col_tail;
                const bfloat128 lb0 = v_bf16_ld_tnsr_partial_b(
                    (int5){col_tail, r, 0, 0, 0}, in0, rem_tail - 1, 0, 0, *((const bfloat128*)&bf_ninf_u16));
                ushort128 raw0a = *((const ushort128*)&lb0);
                const bool128 oob_tail = v_u16_cmp_geq_b(lane_u16, (unsigned short)rem_tail);
                raw0a = v_u16_mov_vb(bf_ninf_u16, 0, raw0a, oob_tail, 0);
                const ushort128 r0 = v_u16_sel_eq_u16_b(raw0a, (unsigned short)0x8000u, z16, raw0a);
                const ushort128 u0 = r0 ^ v_u16_sel_less_u16_b(r0, (unsigned short)0x8000u, (ushort128)0x8000u, (ushort128)0xffffu);
                df2b_tk_u[v_full] = u0;
                f1a = v_i16_add_vb(f1a, 1, 0, f1a, v_u16_cmp_geq_b(u0, tr1_14), 0);
                f2a = v_i16_add_vb(f2a, 1, 0, f2a, v_u16_cmp_geq_b(u0, tr2_14), 0);
                f3a = v_i16_add_vb(f3a, 1, 0, f3a, v_u16_cmp_geq_b(u0, tr3_14), 0);
            }

            uint64 threshold = 0;
            threshold = v_u32_sel_geq_i32_b(df2b_tk_sum16(f1a + f1b, m4, m2, m1), 16, (uint64)0x4000u, threshold);
            threshold = v_u32_sel_geq_i32_b(df2b_tk_sum16(f2a + f2b, m4, m2, m1), 16, (uint64)0x8000u, threshold);
            threshold = v_u32_sel_geq_i32_b(df2b_tk_sum16(f3a + f3b, m4, m2, m1), 16, (uint64)0xc000u, threshold);

#pragma loop_unroll(1)
            for (int bit = 13; bit >= 0; --bit) {
                const uint64 cand = threshold | ((uint64)1u << bit);
                const ushort128 tr = df2b_tk_bcast_u16(cand);
                short128 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                int ti = 0;
#pragma loop_unroll(1)
                for (; ti + 7 < v_cnt; ti += 8) {
                    c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(df2b_tk_u[ti + 0], tr), 0);
                    c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(df2b_tk_u[ti + 1], tr), 0);
                    c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(df2b_tk_u[ti + 2], tr), 0);
                    c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(df2b_tk_u[ti + 3], tr), 0);
                    c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(df2b_tk_u[ti + 4], tr), 0);
                    c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(df2b_tk_u[ti + 5], tr), 0);
                    c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(df2b_tk_u[ti + 6], tr), 0);
                    c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(df2b_tk_u[ti + 7], tr), 0);
                }
#pragma loop_unroll(1)
                for (; ti < v_cnt; ++ti) {
                    c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(df2b_tk_u[ti], tr), 0);
                }
                const int64 cnt = df2b_tk_sum16((c0 + c1) + (c2 + c3), m4, m2, m1);
                threshold = v_u32_sel_geq_i32_b(cnt, 16, cand, threshold);
            }

            const ushort128 th16 = df2b_tk_bcast_u16(threshold);
            short128 g0 = 0, g1 = 0, g2 = 0, g3 = 0;
            int ct = 0;
#pragma loop_unroll(1)
            for (; ct + 3 < v_cnt; ct += 4) {
                g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(df2b_tk_u[ct + 0], th16), 0);
                g1 = v_i16_add_vb(g1, 1, 0, g1, v_u16_cmp_grt_b(df2b_tk_u[ct + 1], th16), 0);
                g2 = v_i16_add_vb(g2, 1, 0, g2, v_u16_cmp_grt_b(df2b_tk_u[ct + 2], th16), 0);
                g3 = v_i16_add_vb(g3, 1, 0, g3, v_u16_cmp_grt_b(df2b_tk_u[ct + 3], th16), 0);
            }
#pragma loop_unroll(1)
            for (; ct < v_cnt; ++ct) {
                g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(df2b_tk_u[ct], th16), 0);
            }
            const int64 gt_sum = df2b_tk_sum16((g0 + g1) + (g2 + g3), m4, m2, m1);
            const uint64 rem_eq_32 = (uint64)v_i32_max_b((int64)16 - gt_sum, (int64)0);
            ushort128 rem_eq_v = df2b_tk_bcast_u16(rem_eq_32);

            const int sp = (sqz_pair++) & 1;
            const int5 dst_c = (int5){0, part_base + part, r, 0, 0};
            if (sp == 0) { reset_sqz_cntr(0, 0); reset_sqz_cntr(1, 0); }
            else         { reset_sqz_cntr(2, 0); reset_sqz_cntr(3, 0); }

#pragma loop_unroll(1)
            for (int et = 0; et < v_cnt; et += 2) {
                const ushort128 kva = df2b_tk_u[et];
                const bool128 igta = v_u16_cmp_grt_b(kva, th16);
                const bool128 ieqa = v_u16_cmp_eq_b(kva, th16);
                ushort128 kvb = z16;
                bool128 igtb = (bool128)0, ieqb = (bool128)0;
                if (et + 1 < v_cnt) {
                    kvb  = df2b_tk_u[et + 1];
                    igtb = v_u16_cmp_grt_b(kvb, th16);
                    ieqb = v_u16_cmp_eq_b(kvb, th16);
                }
                bool128 tka, tkb;
                DF2B_TK_EXACT_TAKE2(igta, ieqa, igtb, ieqb, tka, tkb);
                const short128 m16a = v_i16_mov_vb((short128)-1, 0, (short128)0, tka, 0);
                const short128 m16b = v_i16_mov_vb((short128)-1, 0, (short128)0, tkb, 0);
                const int128 m32a = convert_short128_to_int128(m16a, SW_LINEAR);
                const int128 m32b = convert_short128_to_int128(m16b, SW_LINEAR);
                const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&m32a.v1), (char256)0);
                const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&m32a.v2), (char256)0);
                const bool256 b2 = v_i8_cmp_neq_b(*((const char256*)&m32b.v1), (char256)0);
                const bool256 b3 = v_i8_cmp_neq_b(*((const char256*)&m32b.v2), (char256)0);

                const ushort128 ra = kva ^ v_u16_sel_less_u16_b(kva, (unsigned short)0x8000u, (ushort128)0xffffu, (ushort128)0x8000u);
                const ushort128 rb = kvb ^ v_u16_sel_less_u16_b(kvb, (unsigned short)0x8000u, (ushort128)0xffffu, (ushort128)0x8000u);
                const float128 fa = convert_bfloat128_to_float128(*((const bfloat128*)&ra), SW_LINEAR);
                const float128 fb = convert_bfloat128_to_float128(*((const bfloat128*)&rb), SW_LINEAR);
                const int gbase = vocab_offset + c_base + (et << 7);

                if (sp == 0) {
                    v_f32_st_tnsr_sqz(dst_c, out0, 0, fa.v1, 0, b0, 0);
                    v_f32_st_tnsr_sqz(dst_c, out0, 0, fa.v2, 0, b1, 0);
                    v_f32_st_tnsr_sqz(dst_c, out0, 0, fb.v1, 0, b2, 0);
                    v_f32_st_tnsr_sqz(dst_c, out0, 0, fb.v2, 0, b3, 0);
                    v_i32_st_tnsr_sqz(dst_c, out1, 1, lane64 + gbase,       0, b0, 0);
                    v_i32_st_tnsr_sqz(dst_c, out1, 1, lane64 + gbase + 64,  0, b1, 0);
                    v_i32_st_tnsr_sqz(dst_c, out1, 1, lane64 + gbase + 128, 0, b2, 0);
                    v_i32_st_tnsr_sqz(dst_c, out1, 1, lane64 + gbase + 192, 0, b3, 0);
                } else {
                    v_f32_st_tnsr_sqz(dst_c, out0, 2, fa.v1, 0, b0, 0);
                    v_f32_st_tnsr_sqz(dst_c, out0, 2, fa.v2, 0, b1, 0);
                    v_f32_st_tnsr_sqz(dst_c, out0, 2, fb.v1, 0, b2, 0);
                    v_f32_st_tnsr_sqz(dst_c, out0, 2, fb.v2, 0, b3, 0);
                    v_i32_st_tnsr_sqz(dst_c, out1, 3, lane64 + gbase,       0, b0, 0);
                    v_i32_st_tnsr_sqz(dst_c, out1, 3, lane64 + gbase + 64,  0, b1, 0);
                    v_i32_st_tnsr_sqz(dst_c, out1, 3, lane64 + gbase + 128, 0, b2, 0);
                    v_i32_st_tnsr_sqz(dst_c, out1, 3, lane64 + gbase + 192, 0, b3, 0);
                }
            }
            if (sp == 0) {
                v_f32_st_tnsr_sqz(dst_c, out0, 0, (float64)0.0f, SW_FLUSH, (bool256)0, 0);
                v_i32_st_tnsr_sqz(dst_c, out1, 1, (int64)0,      SW_FLUSH, (bool256)0, 0);
            } else {
                v_f32_st_tnsr_sqz(dst_c, out0, 2, (float64)0.0f, SW_FLUSH, (bool256)0, 0);
                v_i32_st_tnsr_sqz(dst_c, out1, 3, (int64)0,      SW_FLUSH, (bool256)0, 0);
            }
        }
        return;
    }

    (void)part_base;

    // Stage 1: Exact merge of M = get_dim_size(in0, 0) partial (val, idx) -> top-16
    const int M = get_dim_size(in0, 0);
    for (int r = start[1]; r < end[1]; ++r) {
        float64 prev_v = v_ninf;
        int64 prev_i = v_imax;

#pragma nounroll
        for (int k = 0; k < 16; ++k) {
            float64 bv = v_ninf;
            int64 bi = v_imax;
#pragma nounroll
            for (int c = 0; c < M; c += 64) {
                const int rem = M - c;
                const int5 coord = {c, r, 0, 0, 0};
                float64 lv;
                int64 li;
                if (rem >= 64) {
                    lv = v_f32_ld_tnsr_b(coord, in0);
                    li = v_i32_ld_tnsr_b(coord, in1);
                } else {
                    lv = v_f32_ld_tnsr_partial_b(coord, in0, rem - 1, 0, 0, v_ninf);
                    li = v_i32_ld_tnsr_partial_b(coord, in1, rem - 1, 0, 0, v_imax);
                    const bool64 oob = v_i32_cmp_geq_b(lane64, rem);
                    lv = v_f32_mov_vb(v_ninf, 0, lv, oob, 0);
                    li = v_i32_mov_vb(v_imax, 0, li, oob, 0);
                }
                if (k > 0) {
                    const bool64 elig = v_f32_cmp_less_b(lv, prev_v)
                                      | (v_f32_cmp_eq_b(lv, prev_v) & v_i32_cmp_grt_b(li, prev_i));
                    lv = v_f32_mov_vb(lv, 0, v_ninf, elig, 0);
                    li = v_i32_mov_vb(li, 0, v_imax, elig, 0);
                }
                const float64 nbv = v_f32_max_b(bv, lv);
                const int64 c_old = v_i32_sel_eq_f32_b(bv, nbv, bi, v_imax);
                const int64 c_new = v_i32_sel_eq_f32_b(lv, nbv, li, v_imax);
                bv = nbv;
                bi = v_i32_min_b(c_old, c_new);
            }
            const float64 gmax = dm_row_max(bv);
            const int64 gmin = dm_row_min_i32(v_i32_sel_eq_f32_b(bv, gmax, bi, v_imax));

            const int5 oc = {k, r, 0, 0, 0};
            v_f32_st_tnsr_partial(oc, out0, gmax, 0, 0);
            v_i32_st_tnsr_partial(oc, out1, gmin, 0, 0);

            prev_v = gmax;
            prev_i = gmin;
        }
    }
}

#endif  // DF2B_OP == 7

// =============================================================================
// DF2B_OP == 8: df2_batch_mme_gather
//   24-TPC ctx-only K/V ring gather from 5D KV pool -> 4D contiguous SRAM [128, Ck, 2, B]
//   for 3D BGEMM attention `[2*B, 8*K, 128] x [2*B, Ck, 128]^T`!
//   Overlaps 100% behind Layer-0 QKV and behind Layers 0..3 gate_up MME!
//   Tensors (5):
//     0 in0   k_cache_pool [128, kv_cap, 2, 5, max_slots] BF16 (5D HBM)
//     1 in1   v_cache_pool [128, kv_cap, 2, 5, max_slots] BF16 (5D HBM)
//     2 in2   batch_meta   [64, 6]                        I32  (row0=slot, row1=pos_L)
//     3 out0  s_k_gath     [128, Ck, 2, B]                BF16 (4D SRAM)
//     4 out1  s_v_gath     [128, Ck, 2, B]                BF16 (4D SRAM)
//   SRFs (5): int kv_mask, int win_size, int B_cnt, int k_block, int layer_id.
//   Grid: dim 1 = item in [0 .. B_cnt * (Ck >> 4)) (16 tokens/item, slot b innermost!).
// =============================================================================
#if (DF2B_OP == 8)

void main(tensor in0, tensor in1, tensor in2, tensor out0, tensor out1,
          int kv_mask, int win_size, int B_cnt, int k_block, int layer_id) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const bfloat128 z_bf = (bfloat128)0;
    const int b_rcp = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 5, 0, 0, 0}, in2));

#pragma nounroll
    for (int item = start[1]; item < end[1]; ++item) {
        int tb = (b_rcp > 0)
            ? (int)(((unsigned int)item * (unsigned int)b_rcp) >> 18)
            : df2b_div_small(item, B_cnt);
        int b  = item - tb * B_cnt;
        if (b < 0) { tb -= 1; b += B_cnt; }
        const int t_base = tb << 4;

        const int slot  = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, in2));
        const int pos_L = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 1, 0, 0, 0}, in2));
        int k_base = pos_L + 1 - win_size;
        if (k_base < 0) k_base = 0;
        const int k_max = pos_L - 1;
        const int k_draft_end = pos_L + k_block - 1;

#pragma nounroll
        for (int off = 0; off < 16; off += 4) {
            const int t = t_base + off;
            const int kp0 = k_base + t;
            if (kp0 + 3 <= k_max) {
                const int s0 = (kp0 + 0) & kv_mask;
                const int s1 = (kp0 + 1) & kv_mask;
                const int s2 = (kp0 + 2) & kv_mask;
                const int s3 = (kp0 + 3) & kv_mask;
                const bfloat128 k00 = v_bf16_ld_tnsr_b((int5){0, s0, 0, layer_id, slot}, in0);
                const bfloat128 k01 = v_bf16_ld_tnsr_b((int5){0, s1, 0, layer_id, slot}, in0);
                const bfloat128 k02 = v_bf16_ld_tnsr_b((int5){0, s2, 0, layer_id, slot}, in0);
                const bfloat128 k03 = v_bf16_ld_tnsr_b((int5){0, s3, 0, layer_id, slot}, in0);
                const bfloat128 k10 = v_bf16_ld_tnsr_b((int5){0, s0, 1, layer_id, slot}, in0);
                const bfloat128 k11 = v_bf16_ld_tnsr_b((int5){0, s1, 1, layer_id, slot}, in0);
                const bfloat128 k12 = v_bf16_ld_tnsr_b((int5){0, s2, 1, layer_id, slot}, in0);
                const bfloat128 k13 = v_bf16_ld_tnsr_b((int5){0, s3, 1, layer_id, slot}, in0);
                const bfloat128 v00 = v_bf16_ld_tnsr_b((int5){0, s0, 0, layer_id, slot}, in1);
                const bfloat128 v01 = v_bf16_ld_tnsr_b((int5){0, s1, 0, layer_id, slot}, in1);
                const bfloat128 v02 = v_bf16_ld_tnsr_b((int5){0, s2, 0, layer_id, slot}, in1);
                const bfloat128 v03 = v_bf16_ld_tnsr_b((int5){0, s3, 0, layer_id, slot}, in1);
                const bfloat128 v10 = v_bf16_ld_tnsr_b((int5){0, s0, 1, layer_id, slot}, in1);
                const bfloat128 v11 = v_bf16_ld_tnsr_b((int5){0, s1, 1, layer_id, slot}, in1);
                const bfloat128 v12 = v_bf16_ld_tnsr_b((int5){0, s2, 1, layer_id, slot}, in1);
                const bfloat128 v13 = v_bf16_ld_tnsr_b((int5){0, s3, 1, layer_id, slot}, in1);
                v_bf16_st_tnsr((int5){0, t + 0, 0, b, 0}, out0, k00);
                v_bf16_st_tnsr((int5){0, t + 1, 0, b, 0}, out0, k01);
                v_bf16_st_tnsr((int5){0, t + 2, 0, b, 0}, out0, k02);
                v_bf16_st_tnsr((int5){0, t + 3, 0, b, 0}, out0, k03);
                v_bf16_st_tnsr((int5){0, t + 0, 1, b, 0}, out0, k10);
                v_bf16_st_tnsr((int5){0, t + 1, 1, b, 0}, out0, k11);
                v_bf16_st_tnsr((int5){0, t + 2, 1, b, 0}, out0, k12);
                v_bf16_st_tnsr((int5){0, t + 3, 1, b, 0}, out0, k13);
                v_bf16_st_tnsr((int5){0, t + 0, 0, b, 0}, out1, v00);
                v_bf16_st_tnsr((int5){0, t + 1, 0, b, 0}, out1, v01);
                v_bf16_st_tnsr((int5){0, t + 2, 0, b, 0}, out1, v02);
                v_bf16_st_tnsr((int5){0, t + 3, 0, b, 0}, out1, v03);
                v_bf16_st_tnsr((int5){0, t + 0, 1, b, 0}, out1, v10);
                v_bf16_st_tnsr((int5){0, t + 1, 1, b, 0}, out1, v11);
                v_bf16_st_tnsr((int5){0, t + 2, 1, b, 0}, out1, v12);
                v_bf16_st_tnsr((int5){0, t + 3, 1, b, 0}, out1, v13);
            } else if (kp0 > k_draft_end) {
                v_bf16_st_tnsr((int5){0, t + 0, 0, b, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){0, t + 1, 0, b, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){0, t + 2, 0, b, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){0, t + 3, 0, b, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){0, t + 0, 1, b, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){0, t + 1, 1, b, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){0, t + 2, 1, b, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){0, t + 3, 1, b, 0}, out0, z_bf);
                v_bf16_st_tnsr((int5){0, t + 0, 0, b, 0}, out1, z_bf);
                v_bf16_st_tnsr((int5){0, t + 1, 0, b, 0}, out1, z_bf);
                v_bf16_st_tnsr((int5){0, t + 2, 0, b, 0}, out1, z_bf);
                v_bf16_st_tnsr((int5){0, t + 3, 0, b, 0}, out1, z_bf);
                v_bf16_st_tnsr((int5){0, t + 0, 1, b, 0}, out1, z_bf);
                v_bf16_st_tnsr((int5){0, t + 1, 1, b, 0}, out1, z_bf);
                v_bf16_st_tnsr((int5){0, t + 2, 1, b, 0}, out1, z_bf);
                v_bf16_st_tnsr((int5){0, t + 3, 1, b, 0}, out1, z_bf);
            } else {
#pragma nounroll
                for (int j = 0; j < 4; ++j) {
                    const int tj = t + j;
                    const int kp = k_base + tj;
                    if (kp <= k_max) {
                        const int s = kp & kv_mask;
                        v_bf16_st_tnsr((int5){0, tj, 0, b, 0}, out0, v_bf16_ld_tnsr_b((int5){0, s, 0, layer_id, slot}, in0));
                        v_bf16_st_tnsr((int5){0, tj, 1, b, 0}, out0, v_bf16_ld_tnsr_b((int5){0, s, 1, layer_id, slot}, in0));
                        v_bf16_st_tnsr((int5){0, tj, 0, b, 0}, out1, v_bf16_ld_tnsr_b((int5){0, s, 0, layer_id, slot}, in1));
                        v_bf16_st_tnsr((int5){0, tj, 1, b, 0}, out1, v_bf16_ld_tnsr_b((int5){0, s, 1, layer_id, slot}, in1));
                    } else if (kp > k_draft_end) {
                        v_bf16_st_tnsr((int5){0, tj, 0, b, 0}, out0, z_bf);
                        v_bf16_st_tnsr((int5){0, tj, 1, b, 0}, out0, z_bf);
                        v_bf16_st_tnsr((int5){0, tj, 0, b, 0}, out1, z_bf);
                        v_bf16_st_tnsr((int5){0, tj, 1, b, 0}, out1, z_bf);
                    }
                }
            }
        }
    }
}

#endif  // DF2B_OP == 8

// =============================================================================
// DF2B_OP == 9: df2_batch_qknorm_mme
//   24-TPC MME-direct Q/K 1-centered RMSNorm + NeoX-128 RoPE + dual scatter!
//   Writes q_rot directly to BGEMM layout `mme_q_grp [128, 8, K_block, 2, B]` AND writes
//   draft K/V tokens to BOTH 5D ring cache pool AND 4D MME SRAM gather buffers!
//   Tensors (12):
//     0 in0   q_raw        [2048, R]                       BF16
//     1 in1   kv_raw       [512, R]                        BF16
//     2 in2   q_norm       [128]                           F32
//     3 in3   k_norm       [128]                           F32
//     4 in4   cos_tab      [64, max_pos]                   F32
//     5 in5   sin_tab      [64, max_pos]                   F32
//     6 in6   batch_meta   [64, 6]                         I32
//     7 out0  mme_q_grp    [128, 8, K_block, 2, B]         BF16 (5D SRAM = [2*B, 8*K, 128])
//     8 out1  k_cache_pool [128, kv_cap, 2, 5, max_slots]  BF16 (5D HBM)
//     9 out2  v_cache_pool [128, kv_cap, 2, 5, max_slots]  BF16 (5D HBM)
//    10 out3  s_k_gath     [128, Ck, 2, B]                 BF16 (4D SRAM)
//    11 out4  s_v_gath     [128, Ck, 2, B]                 BF16 (4D SRAM)
//   SRFs (5): float eps, int kv_mask, int win_size, int k_block, int layer_id.
//   Grid: dim 1 = item in [0 .. 2 * R)  (r = item >> 1, kvg = item & 1).
// =============================================================================
#if (DF2B_OP == 9)

void main(tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5, tensor in6,
          tensor out0, tensor out1, tensor out2, tensor out3, tensor out4,
          float eps, int kv_mask, int win_size, int k_block, int layer_id) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const int max_pos = get_dim_size(in4, 1);
    const int Ck      = get_dim_size(out3, 1);
    const float64 qw_lo = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in2);
    const float64 qw_hi = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in2);
    const float64 kw_lo = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in3);
    const float64 kw_hi = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in3);

    const int R = get_dim_size(in0, 1);
    const unsigned int k_mul = df2b_k_mul(k_block);
    for (int item = start[1]; item < end[1]; ++item) {
        const int kvg = (item >= R) ? 1 : 0;
        const int r   = kvg ? (item - R) : item;
        const int b   = (int)(((unsigned int)r * k_mul) >> 10);
        const int lj  = r - b * k_block;

        const int slot  = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, in6));
        const int pos_L = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 1, 0, 0, 0}, in6));
        const int pos   = pos_L + lj;
        const int p     = ((unsigned int)pos < (unsigned int)max_pos) ? pos : 0;
        const int sl    = pos & kv_mask;

        int k_base = pos_L + 1 - win_size;
        if (k_base < 0) k_base = 0;

        const float64 cos64 = v_f32_ld_tnsr_b((int5){0, p, 0, 0, 0}, in4);
        const float64 sin64 = v_f32_ld_tnsr_b((int5){0, p, 0, 0, 0}, in5);

        const bfloat128 k_raw = v_bf16_ld_tnsr_b((int5){kvg << 7, r, 0, 0, 0}, in1);
        const bfloat128 v_raw = v_bf16_ld_tnsr_b((int5){256 + (kvg << 7), r, 0, 0, 0}, in1);
        const bfloat128 k_rot = df2b_norm_rope_d128(k_raw, kw_lo, kw_hi, cos64, sin64, eps);
        v_bf16_st_tnsr((int5){0, sl, kvg, layer_id, slot}, out1, k_rot);
        v_bf16_st_tnsr((int5){0, sl, kvg, layer_id, slot}, out2, v_raw);

        const int gt = pos - k_base;
        if (gt >= 0 && gt < Ck) {
            v_bf16_st_tnsr((int5){0, gt, kvg, b, 0}, out3, k_rot);
            v_bf16_st_tnsr((int5){0, gt, kvg, b, 0}, out4, v_raw);
        }

        const int h_base = kvg << 3;
#pragma nounroll
        for (int h = 0; h < 8; ++h) {
            const bfloat128 q_raw = v_bf16_ld_tnsr_b((int5){(h_base + h) << 7, r, 0, 0, 0}, in0);
            const bfloat128 q_rot = df2b_norm_rope_d128(q_raw, qw_lo, qw_hi, cos64, sin64, eps);
            v_bf16_st_tnsr((int5){0, h, lj, kvg, b}, out0, q_rot);
        }
    }
}

#endif  // DF2B_OP == 9

// =============================================================================
// DF2B_OP == 10: df2_batch_mme_softmax
//   24-TPC balanced 2-row-per-item exact causal + sliding-window softmax on batched BGEMM QK
//   s_s [Ck, 8*K_block, 2*B] F32 -> s_p [Ck, 8*K_block, 2*B] BF16, s_l [1, 8*K_block, 2*B] F32.
//   Slot b is innermost so heterogeneous ctx_len load-balances automatically across all 24 TPCs!
//   Tensors (4): in0=s_s, in1=batch_meta [64, 6] I32, out0=s_p, out1=s_l.
//   SRFs (4): float scale, int win_size, int B_cnt, int k_block.
//   Grid: dim 1 = g in [0 .. B_cnt * 2 * (4 * k_block)).
// =============================================================================
#if (DF2B_OP == 10)

__local__ float64 df2b_sm_s[2][34];  // 17 KiB VLM (supports up to Ck=2176, small_vlm = 0!)

#define DF2BM_EXP2_4(X0,X1,X2,X3, O0,O1,O2,O3) do {                                                         \
    const float64 t0_=v_f32_max_b((X0),0.0f), t1_=v_f32_max_b((X1),0.0f);                                   \
    const float64 t2_=v_f32_max_b((X2),0.0f), t3_=v_f32_max_b((X3),0.0f);                                   \
    const int64 n0_=v_convert_f32_to_i32_b(t0_,SW_RHNE), n1_=v_convert_f32_to_i32_b(t1_,SW_RHNE);           \
    const int64 n2_=v_convert_f32_to_i32_b(t2_,SW_RHNE), n3_=v_convert_f32_to_i32_b(t3_,SW_RHNE);           \
    const float64 f0_=t0_-v_convert_i32_to_f32_b(n0_,0), f1_=t1_-v_convert_i32_to_f32_b(n1_,0);             \
    const float64 f2_=t2_-v_convert_i32_to_f32_b(n2_,0), f3_=t3_-v_convert_i32_to_f32_b(n3_,0);             \
    float64 p0_=f0_*0.0558011f+0.241436f, p1_=f1_*0.0558011f+0.241436f;                                     \
    float64 p2_=f2_*0.0558011f+0.241436f, p3_=f3_*0.0558011f+0.241436f;                                     \
    p0_=p0_*f0_+0.693032f; p1_=p1_*f1_+0.693032f; p2_=p2_*f2_+0.693032f; p3_=p3_*f3_+0.693032f;             \
    p0_=p0_*f0_+1.0f; p1_=p1_*f1_+1.0f; p2_=p2_*f2_+1.0f; p3_=p3_*f3_+1.0f;                                 \
    (O0)=p0_*as_float64(n0_<<23); (O1)=p1_*as_float64(n1_<<23);                                             \
    (O2)=p2_*as_float64(n2_<<23); (O3)=p3_*as_float64(n3_<<23);                                             \
} while (0)

#define DF2BM_RMAX2(V0, V1, O0, O1) do {                                                                \
    float64 a0_ = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0))); \
    float64 a1_ = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1))); \
    a0_ = v_f32_max_b(a0_, v_f32_mov_dual_group_all_b(a0_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a0_));   \
    a1_ = v_f32_max_b(a1_, v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a1_));   \
    a0_ = v_f32_max_b(a0_, v_f32_mov_group_b(a0_, DM_ALL_MASK, DM_SWAP_GRP, a0_));                      \
    a1_ = v_f32_max_b(a1_, v_f32_mov_group_b(a1_, DM_ALL_MASK, DM_SWAP_GRP, a1_));                      \
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, sh4, 0, a0_));                                          \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, sh4, 0, a1_));                                          \
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, sh2, 0, a0_));                                          \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, sh2, 0, a1_));                                          \
    (O0) = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, sh1, 0, a0_));                                         \
    (O1) = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, sh1, 0, a1_));                                         \
} while (0)

#define DF2BM_RSUM2(V0, V1, O0, O1) do {                                                                \
    float64 a0_ = (V0) + v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));    \
    float64 a1_ = (V1) + v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));    \
    a0_ += v_f32_mov_dual_group_all_b(a0_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a0_);                    \
    a1_ += v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a1_);                    \
    a0_ += v_f32_mov_group_b(a0_, DM_ALL_MASK, DM_SWAP_GRP, a0_);                                       \
    a1_ += v_f32_mov_group_b(a1_, DM_ALL_MASK, DM_SWAP_GRP, a1_);                                       \
    a0_ += v_f32_shuffle_b(a0_, sh4, 0, a0_);                                                           \
    a1_ += v_f32_shuffle_b(a1_, sh4, 0, a1_);                                                           \
    a0_ += v_f32_shuffle_b(a0_, sh2, 0, a0_);                                                           \
    a1_ += v_f32_shuffle_b(a1_, sh2, 0, a1_);                                                           \
    (O0) = a0_ + v_f32_shuffle_b(a0_, sh1, 0, a0_);                                                     \
    (O1) = a1_ + v_f32_shuffle_b(a1_, sh1, 0, a1_);                                                     \
} while (0)

void main(tensor in0, tensor in1, tensor out0, tensor out1,
          float scale, int win_size, int B_cnt, int k_block) {
    (void)k_block;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int Ck = get_dim_size(in0, 0);
    const int n_v64 = Ck >> 6;  // 8 (512) or 34 (2176)

    const float kl = scale * 1.44269504088896341f;
    const float64 z0 = 0.0f;
    const float64 neg_m = -1.0e30f;
    const bfloat128 z_bf = (bfloat128)0;

    const uint64 raw_lid = read_lane_id_4b_b();
    const int64 lane64 = as_int64(raw_lid);
    const uint64 lanes8 = raw_lid & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4 = *((const uchar256*)&c4_u);
    const uchar256 sh2 = *((const uchar256*)&c2_u);
    const uchar256 sh1 = *((const uchar256*)&c1_u);

    cache_invalidate(SW_D);
    const int b_rcp = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 5, 0, 0, 0}, in1));

#pragma nounroll
    for (int g = start[1]; g < end[1]; ++g) {
        int u     = (b_rcp > 0)
            ? (int)(((unsigned int)g * (unsigned int)b_rcp) >> 18)
            : df2b_div_small(g, B_cnt);
        int b     = g - u * B_cnt;
        if (b < 0) { u -= 1; b += B_cnt; }
        const int kvg   = u & 1;
        const int rg    = u >> 1;
        const int grp   = (b << 1) | kvg;
        const int r0    = rg << 1;
        const int q_idx = rg >> 2;

        const int pos_L = s_i32_ld_g((__global__ int*)gen_addr((int5){b, 1, 0, 0, 0}, in1));
        int k_base = pos_L + 1 - win_size;
        if (k_base < 0) k_base = 0;

        const int q_pos = pos_L + q_idx;
        int k_beg_r = q_pos + 1 - win_size;
        if (k_beg_r < 0) k_beg_r = 0;
        const int lo_col = k_beg_r - k_base;
        const int hi_col = q_pos - k_base;
        int max_v64 = (hi_col < Ck) ? ((hi_col >> 6) + 1) : n_v64;
        int max_v64_ev = (max_v64 + 1) & ~1;
        if (max_v64_ev > n_v64) max_v64_ev = n_v64;

        float64 mx0 = neg_m, mx1 = neg_m;
#pragma nounroll
        for (int v = 0; v < max_v64_ev; v += 2) {
            const int col0 = v << 6;
            float64 a0 = v_f32_ld_tnsr_b((int5){col0,      r0 + 0, grp, 0, 0}, in0) * kl;
            float64 b0 = v_f32_ld_tnsr_b((int5){col0 + 64, r0 + 0, grp, 0, 0}, in0) * kl;
            float64 a1 = v_f32_ld_tnsr_b((int5){col0,      r0 + 1, grp, 0, 0}, in0) * kl;
            float64 b1 = v_f32_ld_tnsr_b((int5){col0 + 64, r0 + 1, grp, 0, 0}, in0) * kl;
            if (col0 < lo_col || col0 + 127 > hi_col) {
                const int64 cva = lane64 + col0;
                const int64 cvb = cva + 64;
                const bool64 ma = v_i32_cmp_geq_b(cva, lo_col) & v_i32_cmp_leq_b(cva, hi_col);
                const bool64 mb = v_i32_cmp_geq_b(cvb, lo_col) & v_i32_cmp_leq_b(cvb, hi_col);
                a0 = v_f32_mov_vb(a0, 0, neg_m, ma, 0);
                a1 = v_f32_mov_vb(a1, 0, neg_m, ma, 0);
                b0 = v_f32_mov_vb(b0, 0, neg_m, mb, 0);
                b1 = v_f32_mov_vb(b1, 0, neg_m, mb, 0);
            }
            df2b_sm_s[0][v] = a0; df2b_sm_s[0][v + 1] = b0;
            df2b_sm_s[1][v] = a1; df2b_sm_s[1][v + 1] = b1;
            mx0 = v_f32_max_b(mx0, v_f32_max_b(a0, b0));
            mx1 = v_f32_max_b(mx1, v_f32_max_b(a1, b1));
        }

        float64 m0, m1;
        DF2BM_RMAX2(mx0, mx1, m0, m1);
        const float64 nb0 = (float64)127.0f - m0, nb1 = (float64)127.0f - m1;

        float64 sm0 = z0, sm1 = z0;
#pragma nounroll
        for (int v = 0; v < max_v64_ev; v += 2) {
            const int col0 = v << 6;
            float64 a0, b0, a1, b1;
            DF2BM_EXP2_4(df2b_sm_s[0][v] + nb0, df2b_sm_s[0][v + 1] + nb0,
                         df2b_sm_s[1][v] + nb1, df2b_sm_s[1][v + 1] + nb1,
                         a0, b0, a1, b1);
            sm0 += a0 + b0;
            sm1 += a1 + b1;
            v_bf16_st_tnsr((int5){col0, r0 + 0, grp, 0, 0}, out0, df2b_f32_pair_to_bf16_hw(a0, b0));
            v_bf16_st_tnsr((int5){col0, r0 + 1, grp, 0, 0}, out0, df2b_f32_pair_to_bf16_hw(a1, b1));
        }
#pragma nounroll
        for (int v = max_v64_ev; v < n_v64; v += 2) {
            const int col0 = v << 6;
            v_bf16_st_tnsr((int5){col0, r0 + 0, grp, 0, 0}, out0, z_bf);
            v_bf16_st_tnsr((int5){col0, r0 + 1, grp, 0, 0}, out0, z_bf);
        }

        float64 l0, l1;
        DF2BM_RSUM2(sm0, sm1, l0, l1);
        v_f32_st_tnsr_partial((int5){0, r0 + 0, grp, 0, 0}, out1, l0, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r0 + 1, grp, 0, 0}, out1, l1, 0, 0);
    }
}

#endif  // DF2B_OP == 10

// =============================================================================
// DF2B_OP == 11: df2_batch_mme_finalize
//   24-TPC zero-tail finalize of batched MME PV [128, 8*K_block, 2*B] F32 -> attn_out [2048, R] BF16!
//   Tensors (3): in0=s_pv [128, 8*K, 2*B] F32, in1=s_l [1, 8*K, 2*B] F32, out0=attn_out [2048, R] BF16.
//   SRFs (1): int k_block.
//   Grid: dim 1 = item in [0 .. 2 * R)  (r = item >> 1, kvg = item & 1).
// =============================================================================
#if (DF2B_OP == 11)

void main(tensor in0, tensor in1, tensor out0, int k_block) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    cache_invalidate(SW_D);

    const int R = get_dim_size(out0, 1);
    const unsigned int k_mul = df2b_k_mul(k_block);
    for (int item = start[1]; item < end[1]; ++item) {
        const int kvg = (item >= R) ? 1 : 0;
        const int r   = kvg ? (item - R) : item;
        const int b   = (int)(((unsigned int)r * k_mul) >> 10);
        const int lj  = r - b * k_block;
        const int grp = (b << 1) | kvg;
        const int h_base = kvg << 3;
        const int row_base = lj << 3;

#pragma nounroll
        for (int h = 0; h < 8; h += 2) {
            const int r0 = row_base + h;
            const int r1 = r0 + 1;
            const float64 l0 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0, grp, 0, 0}, in1));
            const float64 l1 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, grp, 0, 0}, in1));
            const float64 il0 = dm_rcp(v_f32_max_b(l0, 1.0e-30f));
            const float64 il1 = dm_rcp(v_f32_max_b(l1, 1.0e-30f));
            const float64 a0 = v_f32_ld_tnsr_b((int5){0,  r0, grp, 0, 0}, in0) * il0;
            const float64 a1 = v_f32_ld_tnsr_b((int5){64, r0, grp, 0, 0}, in0) * il0;
            const float64 b0 = v_f32_ld_tnsr_b((int5){0,  r1, grp, 0, 0}, in0) * il1;
            const float64 b1 = v_f32_ld_tnsr_b((int5){64, r1, grp, 0, 0}, in0) * il1;
            v_bf16_st_tnsr((int5){(h_base + h + 0) << 7, r, 0, 0, 0}, out0, df2b_f32_pair_to_bf16_hw(a0, a1));
            v_bf16_st_tnsr((int5){(h_base + h + 1) << 7, r, 0, 0, 0}, out0, df2b_f32_pair_to_bf16_hw(b0, b1));
        }
    }
}

#endif  // DF2B_OP == 11
