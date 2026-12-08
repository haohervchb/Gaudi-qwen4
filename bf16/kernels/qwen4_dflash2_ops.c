// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernels for Qwen4-35B-A3B DFlash2 (`DFlash2DraftModel`).
// 100% LUT-free (`small_vlm = 0`, 80 KiB Large-VLM), strictly < 32 KiB .text per ELF, ZERO V->S!
//
// Compiled via `-DDF2_OP=<0..5>` into 6 compact L1I-resident ELFs (`kernels/build/df2_*.o`):
//   DF2_OP == 0 : df2_rmsnorm_1c         (1-centered RMSNorm [2048, R], optional fused residual add)
//   DF2_OP == 1 : df2_grouped_conv       (DFlashGroupedConv side=0/1, k=2, g=16, B=8, pure-VRF DG broadcast)
//   DF2_OP == 2 : df2_qknorm_neox128_kv  (1-centered q/k_norm(128) + full 128-dim NeoX RoPE + ring KV scatter)
//   DF2_OP == 3 : df2_flash_gqa_d128     (16Q/2KV, D=128, CAUSAL, sliding_window=2048, R=8 Block-8 pure-VRF FlashGQA)
//   DF2_OP == 4 : df2_swiglu_6144        (SwiGLU [12288, R] -> [6144, R] BF16, 24-TPC sliced)
//   DF2_OP == 5 : df2_vocab_top16        (Exact 24-TPC Stage-1 partition top-16 + Stage-2 merge top-16 over V=248320)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef DF2_OP
#define DF2_OP 0
#endif

// Hardware 1-op F32x128 -> BF16x128 linear pack (replaces 10-op manual pack!)
static inline __attribute__((unused)) bfloat128 df2_f32_pair_to_bf16_hw(float64 lo, float64 hi) {
    const float128 p = {lo, hi};
    return convert_float128_to_bfloat128(p, SW_LINEAR);
}

// =============================================================================
// DF2_OP == 0: df2_rmsnorm_1c
//   1-centered RMSNorm on [2048, R] BF16 with w [2048] F32 (raw 1-centered w, NO +1!).
//   flags & 1: fused residual add BEFORE norm:
//     res_out = (in0 + in1).to(bf16)  (out1 may alias in0!)
//     out0    = rmsnorm_1c(res_out, in2, eps)
//   Grid: dim 1 = r in [0 .. R).
// =============================================================================
#if (DF2_OP == 0)

__local__ bfloat128 df2_rn_buf[16];  // 4 KiB VLM (2048 BF16 elements)

void main(tensor in0, tensor in1, tensor in2, tensor out0, tensor out1,
          float eps, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int do_res = flags & 1;
    const float inv_d = 1.0f / 2048.0f;

    for (int r = start[1]; r < end[1]; ++r) {
        float64 mx = 0.0f;
#pragma nounroll
        for (int t = 0; t < 16; t += 2) {
            const int c0 = t << 7;
            bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c0,       r, 0, 0, 0}, in0);
            bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, in0);
            float64_pair_t f0 = v_convert_bf16_to_f32_all_b(b0);
            float64_pair_t f1 = v_convert_bf16_to_f32_all_b(b1);
            if (do_res) {
                const float64_pair_t a0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0,       r, 0, 0, 0}, in1));
                const float64_pair_t a1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, in1));
                b0 = v_convert_f32_to_bf16_all_b((float64_pair_t){f0.v1 + a0.v1, f0.v2 + a0.v2});
                b1 = v_convert_f32_to_bf16_all_b((float64_pair_t){f1.v1 + a1.v1, f1.v2 + a1.v2});
                v_bf16_st_tnsr((int5){c0,       r, 0, 0, 0}, out1, b0);
                v_bf16_st_tnsr((int5){c0 + 128, r, 0, 0, 0}, out1, b1);
                f0 = v_convert_bf16_to_f32_all_b(b0);
                f1 = v_convert_bf16_to_f32_all_b(b1);
            }
            df2_rn_buf[t]     = b0;
            df2_rn_buf[t + 1] = b1;
            mx = v_f32_max_b(mx, v_f32_max_b(v_f32_max_b(v_f32_abs_b(f0.v1), v_f32_abs_b(f0.v2)),
                                             v_f32_max_b(v_f32_abs_b(f1.v1), v_f32_abs_b(f1.v2))));
        }

        const float64 mx_row = dm_row_max(mx);
        const bool64 is_big = v_f32_cmp_grt_b(mx_row, 1.0e15f);
        const float64 sc_in = v_f32_mov_vb(dm_rcp(mx_row), 0, (float64)1.0f, is_big, 0);

        float64 sq0 = 0.0f, sq1 = 0.0f;
#pragma nounroll
        for (int t = 0; t < 16; t += 2) {
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(df2_rn_buf[t]);
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(df2_rn_buf[t + 1]);
            const float64 a0 = f0.v1 * sc_in, b0 = f0.v2 * sc_in;
            const float64 a1 = f1.v1 * sc_in, b1 = f1.v2 * sc_in;
            sq0 = v_f32_mac_b(a0, a0, v_f32_mac_b(b0, b0, sq0));
            sq1 = v_f32_mac_b(a1, a1, v_f32_mac_b(b1, b1, sq1));
        }
        const float64 sum_sq = dm_row_sum(sq0 + sq1);
        const float64 rrms_eff = dm_rsqrt(sum_sq * inv_d + (eps * sc_in) * sc_in) * sc_in;

#pragma nounroll
        for (int t = 0; t < 16; ++t) {
            const int off = t << 7;
            const float128 fl = convert_bfloat128_to_float128(df2_rn_buf[t], SW_LINEAR);
            const float64 w0 = v_f32_ld_tnsr_b((int5){off,      0, 0, 0, 0}, in2);
            const float64 w1 = v_f32_ld_tnsr_b((int5){off + 64, 0, 0, 0, 0}, in2);
            const float64 y0 = (fl.v1 * rrms_eff) * w0;
            const float64 y1 = (fl.v2 * rrms_eff) * w1;
            v_bf16_st_tnsr((int5){off, r, 0, 0, 0}, out0, df2_f32_pair_to_bf16_hw(y0, y1));
        }
    }
}

#endif  // DF2_OP == 0

// =============================================================================
// DF2_OP == 1: df2_grouped_conv
//   Exact DFlashGroupedConv (k=2, g=16, B=8, H=2048):
//     in0  z           [2048, 8]    BF16
//     in1  base_kernel [2048, 2, 2] F32   (dim0=ch, dim1=tap 0..1, dim2=side 0..1)
//     in2  delta_all   [512, 8]     BF16  (per row j: [side=0 tap=0(128), s0 t1(128), s1 t0(128), s1 t1(128)])
//     out0 y           [2048, 8]    BF16
//   SRF: int side (0 = prepare, 1 = finish).
//   Grid: dim 1 = item in [0 .. 16)  (j = item >> 1, half = item & 1 -> 1024 cols / item across 16 TPCs!).
// =============================================================================
#if (DF2_OP == 1)

// Apply 256-channel slice (16 groups from dual-group `DG_SRC` of d64_t0 / d64_t1) at col_off.
#define DF2_CONV_256(DG_SRC, COL_OFF) do {                                                              \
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
    if (j >= 1) {                                                                                       \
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
    v_bf16_st_tnsr((int5){cb_,       j, 0, 0, 0}, out0, df2_f32_pair_to_bf16_hw(o0_, o1_));          \
    v_bf16_st_tnsr((int5){cb_ + 128, j, 0, 0, 0}, out0, df2_f32_pair_to_bf16_hw(o2_, o3_));          \
} while (0)

void main(tensor in0, tensor in1, tensor in2, tensor out0, int side) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const uint64 raw_lid = read_lane_id_4b_b();
    const int64 lane_bit3 = as_int64(raw_lid & 8u);
    const uint64 dg_id = (raw_lid >> 4) & 3u;
    const uint64 m0123_u = (dg_id | 0x80u) * 0x01010101u;
    const uint64 m4567_u = ((dg_id + 4u) | 0x80u) * 0x01010101u;
    const uchar256 m0123 = *((const uchar256*)&m0123_u);
    const uchar256 m4567 = *((const uchar256*)&m4567_u);
    const int side_col = side << 8;  // side * 256

    for (int item = start[1]; item < end[1]; ++item) {
        const int j = item >> 1;
        const int hf = item & 1;
        const int col_base = hf << 10;  // 0 or 1024

        const float128 dt0 = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){side_col, j, 0, 0, 0}, in2), SW_LINEAR);
        const float64 d64_t0 = hf ? dt0.v2 : dt0.v1;

        float64 d64_t1 = 0.0f;
        if (j >= 1) {
            const float128 dt1 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){side_col + 128, j, 0, 0, 0}, in2), SW_LINEAR);
            d64_t1 = hf ? dt1.v2 : dt1.v1;
        }

        DF2_CONV_256(0, col_base +   0);
        DF2_CONV_256(1, col_base + 256);
        DF2_CONV_256(2, col_base + 512);
        DF2_CONV_256(3, col_base + 768);
    }
}

#endif  // DF2_OP == 1

// =============================================================================
// DF2_OP == 2: df2_qknorm_neox128_kv
//   1-centered q_norm/k_norm (D=128) + full 128-dim NeoX RoPE + ring KV cache scatter.
//   Handles BOTH context overwrite (`flags & 1 == 0`, R = R_ctx) AND draft block (`flags & 1 == 1`, R = 8)!
//   Tensors:
//     0 in0   q_in    [2048, R]        BF16 (unread if !(flags & 1))
//     1 in1   kv_in   [512, R]         BF16 ([0:256]=K 2x128, [256:512]=V 2x128)
//     2 in2   q_norm  [128]            F32  (unread if !(flags & 1))
//     3 in3   k_norm  [128]            F32
//     4 in4   cos_tab [64, max_pos]    F32
//     5 in5   sin_tab [64, max_pos]    F32
//     6 out0  q_out   [128, 16, R]     BF16 (unwritten if !(flags & 1))
//     7 out1  k_cache [128, kv_cap, 2] BF16
//     8 out2  v_cache [128, kv_cap, 2] BF16
//   SRFs: float eps, int pos_start, int kv_mask (kv_cap - 1), int flags (bit 0 = do_q).
//   Grid: dim 1 = r in [0 .. R).
// =============================================================================
// Helper: 1-centered RMSNorm(D=128) + BF16 round + full 128-dim NeoX RoPE (shared by OP=2, 14, 15)
#if (DF2_OP == 2) || (DF2_OP == 14) || (DF2_OP == 15)
static inline bfloat128 df2_norm_rope_d128(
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

    // Round post-norm to BF16 to match PyTorch BF16 rms_norm_1c -> NeoX RoPE bit-for-bit
    const float64 n0 = dm_bf16_round64((s0 * rrms) * w_lo);
    const float64 n1 = dm_bf16_round64((s1 * rrms) * w_hi);

    // Full 128-dim NeoX RoPE: y_lo = n0*cos - n1*sin, y_hi = n1*cos + n0*sin
    const float64 r0 = v_f32_mac_b(-n1, sin64, n0 * cos64);
    const float64 r1 = v_f32_mac_b( n0, sin64, n1 * cos64);
    return df2_f32_pair_to_bf16_hw(r0, r1);
}
#endif

#if (DF2_OP == 2)

void main(tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5,
          tensor out0, tensor out1, tensor out2,
          float eps, int pos_start, int kv_mask, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int do_q    = flags & 1;
    const int max_pos = get_dim_size(in4, 1);

    const float64 kw_lo = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in3);
    const float64 kw_hi = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in3);
    float64 qw_lo = 0.0f, qw_hi = 0.0f;
    if (do_q) {
        qw_lo = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in2);
        qw_hi = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in2);
    }

#pragma nounroll
    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = pos_start + r;
        const int p = ((unsigned int)pos < (unsigned int)max_pos) ? pos : 0;
        const int sl = pos & kv_mask;

        const float64 cos64 = v_f32_ld_tnsr_b((int5){0, p, 0, 0, 0}, in4);
        const float64 sin64 = v_f32_ld_tnsr_b((int5){0, p, 0, 0, 0}, in5);

#pragma nounroll
        for (int h = 0; h < 2; ++h) {
            const bfloat128 k_raw = v_bf16_ld_tnsr_b((int5){h << 7, r, 0, 0, 0}, in1);
            const bfloat128 v_raw = v_bf16_ld_tnsr_b((int5){256 + (h << 7), r, 0, 0, 0}, in1);
            const bfloat128 k_rot = df2_norm_rope_d128(k_raw, kw_lo, kw_hi, cos64, sin64, eps);
            v_bf16_st_tnsr((int5){0, sl, h, 0, 0}, out1, k_rot);
            v_bf16_st_tnsr((int5){0, sl, h, 0, 0}, out2, v_raw);
        }

        if (do_q) {
#pragma nounroll
            for (int h = 0; h < 16; ++h) {
                const bfloat128 q_raw = v_bf16_ld_tnsr_b((int5){h << 7, r, 0, 0, 0}, in0);
                const bfloat128 q_rot = df2_norm_rope_d128(q_raw, qw_lo, qw_hi, cos64, sin64, eps);
                v_bf16_st_tnsr((int5){0, h, r, 0, 0}, out0, q_rot);
            }
        }
    }
}

#endif  // DF2_OP == 2

// =============================================================================
// DF2_OP == 3: df2_flash_gqa_d128
//   Exact 16Q / 2KV (8:1 GQA), D = 128, CAUSAL, sliding_window = 2048, R = 8 queries!
//   Single-pass Block-8 Pure-VRF FlashGQA (only 5 KiB VLM, all 8-head D=128 accumulators live in VRF!).
//   Tensors:
//     0 in0   q_in    [128, 16, 8]     BF16
//     1 in1   k_cache [128, kv_cap, 2] BF16
//     2 in2   v_cache [128, kv_cap, 2] BF16
//     3 out0  o_bf16  [2048, 8]        BF16
//   SRFs: float scale (1/sqrt(128)), int pos_L, int kv_mask (kv_cap - 1), int win_size (2048).
//   Grid: dim 1 = item in [0 .. 16)  (r = item >> 1, kvg = item & 1 -> 16 TPCs!).
// =============================================================================
#if (DF2_OP == 3)

__local__ bfloat128 df2_q[8];     // 2 KiB
__local__ bfloat128 df2_kv[8];    // 2 KiB (reused for K then V per Block-8!)
__local__ float64   df2_s[8];     // 2 KiB
__local__ float64   df2_oe[8];    // 2 KiB
__local__ float64   df2_oo[8];    // 2 KiB
__local__ float64   df2_m[8];     // 2 KiB
__local__ float64   df2_l[8];     // 2 KiB  (total 14 KiB <= 80 KiB Large-VLM, small_vlm=0!)

#define DF2_EXP2_4(X0, X1, X2, X3, O0, O1, O2, O3) do {                                                 \
    const float64 t0_ = v_f32_max_b((X0) + (float64)127.0f, 0.0f);                                      \
    const float64 t1_ = v_f32_max_b((X1) + (float64)127.0f, 0.0f);                                      \
    const float64 t2_ = v_f32_max_b((X2) + (float64)127.0f, 0.0f);                                      \
    const float64 t3_ = v_f32_max_b((X3) + (float64)127.0f, 0.0f);                                      \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                             \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                             \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                             \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                             \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                           \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                           \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                           \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                           \
    const float64 f2_0_ = f0_ * f0_, f2_1_ = f1_ * f1_, f2_2_ = f2_ * f2_, f2_3_ = f3_ * f3_;           \
    const float64 q0_0_ = v_f32_mac_b(f0_, 0.693147182f, (float64)1.0f);                                \
    const float64 q0_1_ = v_f32_mac_b(f1_, 0.693147182f, (float64)1.0f);                                \
    const float64 q0_2_ = v_f32_mac_b(f2_, 0.693147182f, (float64)1.0f);                                \
    const float64 q0_3_ = v_f32_mac_b(f3_, 0.693147182f, (float64)1.0f);                                \
    const float64 q1_0_ = v_f32_mac_b(f0_, 0.0555036739f, (float64)0.240224212f);                       \
    const float64 q1_1_ = v_f32_mac_b(f1_, 0.0555036739f, (float64)0.240224212f);                       \
    const float64 q1_2_ = v_f32_mac_b(f2_, 0.0555036739f, (float64)0.240224212f);                       \
    const float64 q1_3_ = v_f32_mac_b(f3_, 0.0555036739f, (float64)0.240224212f);                       \
    const float64 q2_0_ = v_f32_mac_b(f0_, 0.00133856502f, (float64)0.00966100488f);                    \
    const float64 q2_1_ = v_f32_mac_b(f1_, 0.00133856502f, (float64)0.00966100488f);                    \
    const float64 q2_2_ = v_f32_mac_b(f2_, 0.00133856502f, (float64)0.00966100488f);                    \
    const float64 q2_3_ = v_f32_mac_b(f3_, 0.00133856502f, (float64)0.00966100488f);                    \
    const float64 hi0_ = v_f32_mac_b(q2_0_, f2_0_, q1_0_);                                              \
    const float64 hi1_ = v_f32_mac_b(q2_1_, f2_1_, q1_1_);                                              \
    const float64 hi2_ = v_f32_mac_b(q2_2_, f2_2_, q1_2_);                                              \
    const float64 hi3_ = v_f32_mac_b(q2_3_, f2_3_, q1_3_);                                              \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                     \
    (O0) = v_f32_mac_b(hi0_, f2_0_, q0_0_) * as_float64(b0_);                                           \
    (O1) = v_f32_mac_b(hi1_, f2_1_, q0_1_) * as_float64(b1_);                                           \
    (O2) = v_f32_mac_b(hi2_, f2_2_, q0_2_) * as_float64(b2_);                                           \
    (O3) = v_f32_mac_b(hi3_, f2_3_, q0_3_) * as_float64(b3_);                                           \
} while (0)

#define DF2_MAX8_4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                 \
    float64 a0_ = v_f32_max_b((V0), v_f32_shuffle_b((V0), m4, 0, (V0)));                                \
    float64 a1_ = v_f32_max_b((V1), v_f32_shuffle_b((V1), m4, 0, (V1)));                                \
    float64 a2_ = v_f32_max_b((V2), v_f32_shuffle_b((V2), m4, 0, (V2)));                                \
    float64 a3_ = v_f32_max_b((V3), v_f32_shuffle_b((V3), m4, 0, (V3)));                                \
    a0_ = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, m2, 0, a0_));                                           \
    a1_ = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, m2, 0, a1_));                                           \
    a2_ = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, m2, 0, a2_));                                           \
    a3_ = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, m2, 0, a3_));                                           \
    (O0) = v_f32_max_b(a0_, v_f32_shuffle_b(a0_, m1, 0, a0_));                                          \
    (O1) = v_f32_max_b(a1_, v_f32_shuffle_b(a1_, m1, 0, a1_));                                          \
    (O2) = v_f32_max_b(a2_, v_f32_shuffle_b(a2_, m1, 0, a2_));                                          \
    (O3) = v_f32_max_b(a3_, v_f32_shuffle_b(a3_, m1, 0, a3_));                                          \
} while (0)

#define DF2_SUM8_4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                 \
    float64 a0_ = (V0) + v_f32_shuffle_b((V0), m4, 0, (V0));                                            \
    float64 a1_ = (V1) + v_f32_shuffle_b((V1), m4, 0, (V1));                                            \
    float64 a2_ = (V2) + v_f32_shuffle_b((V2), m4, 0, (V2));                                            \
    float64 a3_ = (V3) + v_f32_shuffle_b((V3), m4, 0, (V3));                                            \
    a0_ += v_f32_shuffle_b(a0_, m2, 0, a0_);                                                            \
    a1_ += v_f32_shuffle_b(a1_, m2, 0, a1_);                                                            \
    a2_ += v_f32_shuffle_b(a2_, m2, 0, a2_);                                                            \
    a3_ += v_f32_shuffle_b(a3_, m2, 0, a3_);                                                            \
    (O0) = a0_ + v_f32_shuffle_b(a0_, m1, 0, a0_);                                                      \
    (O1) = a1_ + v_f32_shuffle_b(a1_, m1, 0, a1_);                                                      \
    (O2) = a2_ + v_f32_shuffle_b(a2_, m1, 0, a2_);                                                      \
    (O3) = a3_ + v_f32_shuffle_b(a3_, m1, 0, a3_);                                                      \
} while (0)

static inline float64_pair_t df2_dot4_2h_d128(const bfloat128 qa, const bfloat128 qb, int kbase) {
    const float128 p0a = v_bf16_mul_acc32_b(qa, df2_kv[kbase + 0], 0);
    const float128 p0b = v_bf16_mul_acc32_b(qb, df2_kv[kbase + 0], 0);
    const float128 p1a = v_bf16_mul_acc32_b(qa, df2_kv[kbase + 1], 0);
    const float128 p1b = v_bf16_mul_acc32_b(qb, df2_kv[kbase + 1], 0);

    const float64 d0a = p0a.v1 + p0a.v2, d0b = p0b.v1 + p0b.v2;
    const float64 d1a = p1a.v1 + p1a.v2, d1b = p1b.v1 + p1b.v2;
    const float64 a0a = v_f32_mov_dual_group_all_b(d1a, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d0a)
                      + v_f32_mov_dual_group_all_b(d0a, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d1a);
    const float64 a0b = v_f32_mov_dual_group_all_b(d1b, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d0b)
                      + v_f32_mov_dual_group_all_b(d0b, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d1b);

    const float128 p2a = v_bf16_mul_acc32_b(qa, df2_kv[kbase + 2], 0);
    const float128 p2b = v_bf16_mul_acc32_b(qb, df2_kv[kbase + 2], 0);
    const float128 p3a = v_bf16_mul_acc32_b(qa, df2_kv[kbase + 3], 0);
    const float128 p3b = v_bf16_mul_acc32_b(qb, df2_kv[kbase + 3], 0);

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

static inline float64_pair_t df2_dot8_pack2_d128(
    int ha, int hb, float kl, int blk_len,
    int64 lane_mod8, int64 lane_mod4,
    uchar256 m4, uchar256 m2, uchar256 m1, float64 neg_m)
{
    const float64_pair_t p0 = df2_dot4_2h_d128(df2_q[ha], df2_q[hb], 0);
    const float64_pair_t p1 = df2_dot4_2h_d128(df2_q[ha], df2_q[hb], 4);
    float64 ba0 = p0.v1, bb0 = p0.v2, ba1 = p1.v1, bb1 = p1.v2;

    ba0 += v_f32_mov_group_b(ba0, DM_ALL_MASK, DM_SWAP_GRP, ba0);
    bb0 += v_f32_mov_group_b(bb0, DM_ALL_MASK, DM_SWAP_GRP, bb0);
    ba1 += v_f32_mov_group_b(ba1, DM_ALL_MASK, DM_SWAP_GRP, ba1);
    bb1 += v_f32_mov_group_b(bb1, DM_ALL_MASK, DM_SWAP_GRP, bb1);

    ba0 += v_f32_shuffle_b(ba0, m4, 0, ba0); bb0 += v_f32_shuffle_b(bb0, m4, 0, bb0);
    ba1 += v_f32_shuffle_b(ba1, m4, 0, ba1); bb1 += v_f32_shuffle_b(bb1, m4, 0, bb1);
    ba0 += v_f32_shuffle_b(ba0, m2, 0, ba0); bb0 += v_f32_shuffle_b(bb0, m2, 0, bb0);
    ba1 += v_f32_shuffle_b(ba1, m2, 0, ba1); bb1 += v_f32_shuffle_b(bb1, m2, 0, bb1);
    ba0 += v_f32_shuffle_b(ba0, m1, 0, ba0); bb0 += v_f32_shuffle_b(bb0, m1, 0, bb0);
    ba1 += v_f32_shuffle_b(ba1, m1, 0, ba1); bb1 += v_f32_shuffle_b(bb1, m1, 0, bb1);

    const float64 a0 = v_f32_mov_dual_group_all_b(ba0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ba0);
    const float64 b0 = v_f32_mov_dual_group_all_b(bb0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, bb0);
    const float64 a4 = v_f32_mov_dual_group_all_b(ba1, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ba1);
    const float64 b4 = v_f32_mov_dual_group_all_b(bb1, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, bb1);

    const float64 a1 = v_f32_mov_dual_group_all_b(ba0, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, ba0);
    const float64 b1 = v_f32_mov_dual_group_all_b(bb0, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, bb0);
    const float64 a5 = v_f32_mov_dual_group_all_b(ba1, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, ba1);
    const float64 b5 = v_f32_mov_dual_group_all_b(bb1, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, bb1);
    float64 sa03 = v_f32_sel_eq_i32_b(lane_mod4, 1, a1, a0);
    float64 sb03 = v_f32_sel_eq_i32_b(lane_mod4, 1, b1, b0);
    float64 sa47 = v_f32_sel_eq_i32_b(lane_mod4, 1, a5, a4);
    float64 sb47 = v_f32_sel_eq_i32_b(lane_mod4, 1, b5, b4);

    const float64 a2 = v_f32_mov_dual_group_all_b(ba0, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, ba0);
    const float64 b2 = v_f32_mov_dual_group_all_b(bb0, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, bb0);
    const float64 a6 = v_f32_mov_dual_group_all_b(ba1, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, ba1);
    const float64 b6 = v_f32_mov_dual_group_all_b(bb1, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, bb1);
    sa03 = v_f32_sel_eq_i32_b(lane_mod4, 2, a2, sa03);
    sb03 = v_f32_sel_eq_i32_b(lane_mod4, 2, b2, sb03);
    sa47 = v_f32_sel_eq_i32_b(lane_mod4, 2, a6, sa47);
    sb47 = v_f32_sel_eq_i32_b(lane_mod4, 2, b6, sb47);

    const float64 a3 = v_f32_mov_dual_group_all_b(ba0, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, ba0);
    const float64 b3 = v_f32_mov_dual_group_all_b(bb0, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, bb0);
    const float64 a7 = v_f32_mov_dual_group_all_b(ba1, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, ba1);
    const float64 b7 = v_f32_mov_dual_group_all_b(bb1, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, bb1);
    sa03 = v_f32_sel_eq_i32_b(lane_mod4, 3, a3, sa03);
    sb03 = v_f32_sel_eq_i32_b(lane_mod4, 3, b3, sb03);
    sa47 = v_f32_sel_eq_i32_b(lane_mod4, 3, a7, sa47);
    sb47 = v_f32_sel_eq_i32_b(lane_mod4, 3, b7, sb47);

    float64 sa = v_f32_sel_less_i32_b(lane_mod8, 4, sa03, sa47) * kl;
    float64 sb = v_f32_sel_less_i32_b(lane_mod8, 4, sb03, sb47) * kl;
    sa = v_f32_sel_less_i32_b(lane_mod8, blk_len, sa, neg_m);
    sb = v_f32_sel_less_i32_b(lane_mod8, blk_len, sb, neg_m);
    float64_pair_t res = {sa, sb};
    return res;
}

void main(tensor in0, tensor in1, tensor in2, tensor out0,
          float scale, int pos_L, int kv_mask, int win_size) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const float log2e = 1.44269504088896341f;
    const float kl = scale * log2e;
    const float64 z0 = 0.0f;
    const float64 neg_m = -1.0e30f;

    const uint64 raw_lid = read_lane_id_4b_b();
    const uint64 lanes8 = raw_lid & 7u;
    const int64 lane_mod8 = as_int64(lanes8);
    const int64 lane_mod4 = as_int64(raw_lid & 3u);
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    for (int item = start[1]; item < end[1]; ++item) {
        const int r = item & 7;
        const int kvg = item >> 3;
        const int h_base = kvg << 3;

        const int q_pos = pos_L + r;
        const int k_end = q_pos + 1;
        int k_beg = k_end - win_size;
        if (k_beg < 0) k_beg = 0;
        const int k_total = k_end - k_beg;
        if (k_total <= 0) continue;

#pragma nounroll
        for (int h = 0; h < 8; ++h) {
            df2_q[h]  = v_bf16_ld_tnsr_b((int5){0, h_base + h, r, 0, 0}, in0);
            df2_oe[h] = z0;
            df2_oo[h] = z0;
            df2_m[h]  = neg_m;
            df2_l[h]  = z0;
        }

#pragma nounroll
        for (int off = 0; off < k_total; off += 8) {
            const int t = k_beg + off;
            const int rem = k_total - off;
            const int blk_len = (rem < 8) ? rem : 8;

            // Load 8 K vectors into VLM (pipelined 8-wide fast path when blk_len == 8!)
            if (blk_len == 8) {
                const bfloat128 k0 = v_bf16_ld_tnsr_b((int5){0, (t + 0) & kv_mask, kvg, 0, 0}, in1);
                const bfloat128 k1 = v_bf16_ld_tnsr_b((int5){0, (t + 1) & kv_mask, kvg, 0, 0}, in1);
                const bfloat128 k2 = v_bf16_ld_tnsr_b((int5){0, (t + 2) & kv_mask, kvg, 0, 0}, in1);
                const bfloat128 k3 = v_bf16_ld_tnsr_b((int5){0, (t + 3) & kv_mask, kvg, 0, 0}, in1);
                const bfloat128 k4 = v_bf16_ld_tnsr_b((int5){0, (t + 4) & kv_mask, kvg, 0, 0}, in1);
                const bfloat128 k5 = v_bf16_ld_tnsr_b((int5){0, (t + 5) & kv_mask, kvg, 0, 0}, in1);
                const bfloat128 k6 = v_bf16_ld_tnsr_b((int5){0, (t + 6) & kv_mask, kvg, 0, 0}, in1);
                const bfloat128 k7 = v_bf16_ld_tnsr_b((int5){0, (t + 7) & kv_mask, kvg, 0, 0}, in1);
                df2_kv[0] = k0; df2_kv[1] = k1; df2_kv[2] = k2; df2_kv[3] = k3;
                df2_kv[4] = k4; df2_kv[5] = k5; df2_kv[6] = k6; df2_kv[7] = k7;
            } else {
#pragma nounroll
                for (int j = 0; j < 8; ++j) {
                    const int tj = (j < blk_len) ? (t + j) : t;
                    df2_kv[j] = v_bf16_ld_tnsr_b((int5){0, tj & kv_mask, kvg, 0, 0}, in1);
                }
            }

            // 8 heads x 8 KVs D=128 dot products
#pragma nounroll
            for (int h = 0; h < 8; h += 2) {
                const float64_pair_t spv = df2_dot8_pack2_d128(
                    h, h + 1, kl, blk_len, lane_mod8, lane_mod4, m4, m2, m1, neg_m);
                df2_s[h]     = spv.v1;
                df2_s[h + 1] = spv.v2;
            }
            const float64 s0 = df2_s[0], s1 = df2_s[1], s2 = df2_s[2], s3 = df2_s[3];
            const float64 s4 = df2_s[4], s5 = df2_s[5], s6 = df2_s[6], s7 = df2_s[7];

            // Online Block-8 Softmax
            float64 mb0, mb1, mb2, mb3, mb4, mb5, mb6, mb7;
            DF2_MAX8_4(s0, s1, s2, s3, mb0, mb1, mb2, mb3);
            DF2_MAX8_4(s4, s5, s6, s7, mb4, mb5, mb6, mb7);

            const float64 om0 = df2_m[0], om1 = df2_m[1], om2 = df2_m[2], om3 = df2_m[3];
            const float64 om4 = df2_m[4], om5 = df2_m[5], om6 = df2_m[6], om7 = df2_m[7];
            const float64 nm0 = v_f32_max_b(om0, mb0), nm1 = v_f32_max_b(om1, mb1);
            const float64 nm2 = v_f32_max_b(om2, mb2), nm3 = v_f32_max_b(om3, mb3);
            const float64 nm4 = v_f32_max_b(om4, mb4), nm5 = v_f32_max_b(om5, mb5);
            const float64 nm6 = v_f32_max_b(om6, mb6), nm7 = v_f32_max_b(om7, mb7);
            df2_m[0] = nm0; df2_m[1] = nm1; df2_m[2] = nm2; df2_m[3] = nm3;
            df2_m[4] = nm4; df2_m[5] = nm5; df2_m[6] = nm6; df2_m[7] = nm7;

            float64 a0, a1, a2, a3, a4, a5, a6, a7;
            DF2_EXP2_4(om0 - nm0, om1 - nm1, om2 - nm2, om3 - nm3, a0, a1, a2, a3);
            DF2_EXP2_4(om4 - nm4, om5 - nm5, om6 - nm6, om7 - nm7, a4, a5, a6, a7);

            float64 p0, p1, p2, p3, p4, p5, p6, p7;
            DF2_EXP2_4(s0 - nm0, s1 - nm1, s2 - nm2, s3 - nm3, p0, p1, p2, p3);
            DF2_EXP2_4(s4 - nm4, s5 - nm5, s6 - nm6, s7 - nm7, p4, p5, p6, p7);

            float64 lb0, lb1, lb2, lb3, lb4, lb5, lb6, lb7;
            DF2_SUM8_4(p0, p1, p2, p3, lb0, lb1, lb2, lb3);
            DF2_SUM8_4(p4, p5, p6, p7, lb4, lb5, lb6, lb7);
            df2_l[0] = v_f32_mac_b(df2_l[0], a0, lb0); df2_l[1] = v_f32_mac_b(df2_l[1], a1, lb1);
            df2_l[2] = v_f32_mac_b(df2_l[2], a2, lb2); df2_l[3] = v_f32_mac_b(df2_l[3], a3, lb3);
            df2_l[4] = v_f32_mac_b(df2_l[4], a4, lb4); df2_l[5] = v_f32_mac_b(df2_l[5], a5, lb5);
            df2_l[6] = v_f32_mac_b(df2_l[6], a6, lb6); df2_l[7] = v_f32_mac_b(df2_l[7], a7, lb7);

            // Load V[0..blk_len-1] into dead df2_kv[] (pipelined 8-wide fast path when blk_len == 8!)
            if (blk_len == 8) {
                const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0, (t + 0) & kv_mask, kvg, 0, 0}, in2);
                const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){0, (t + 1) & kv_mask, kvg, 0, 0}, in2);
                const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){0, (t + 2) & kv_mask, kvg, 0, 0}, in2);
                const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){0, (t + 3) & kv_mask, kvg, 0, 0}, in2);
                const bfloat128 v4 = v_bf16_ld_tnsr_b((int5){0, (t + 4) & kv_mask, kvg, 0, 0}, in2);
                const bfloat128 v5 = v_bf16_ld_tnsr_b((int5){0, (t + 5) & kv_mask, kvg, 0, 0}, in2);
                const bfloat128 v6 = v_bf16_ld_tnsr_b((int5){0, (t + 6) & kv_mask, kvg, 0, 0}, in2);
                const bfloat128 v7 = v_bf16_ld_tnsr_b((int5){0, (t + 7) & kv_mask, kvg, 0, 0}, in2);
                df2_kv[0] = v0; df2_kv[1] = v1; df2_kv[2] = v2; df2_kv[3] = v3;
                df2_kv[4] = v4; df2_kv[5] = v5; df2_kv[6] = v6; df2_kv[7] = v7;
            } else {
                int jv = 0;
#pragma nounroll
                do {
                    df2_kv[jv] = v_bf16_ld_tnsr_b((int5){0, (t + jv) & kv_mask, kvg, 0, 0}, in2);
                    ++jv;
                } while (jv < blk_len);
            }

            float64 oe0 = df2_oe[0] * a0, oo0 = df2_oo[0] * a0;
            float64 oe1 = df2_oe[1] * a1, oo1 = df2_oo[1] * a1;
            float64 oe2 = df2_oe[2] * a2, oo2 = df2_oo[2] * a2;
            float64 oe3 = df2_oe[3] * a3, oo3 = df2_oo[3] * a3;
            float64 oe4 = df2_oe[4] * a4, oo4 = df2_oo[4] * a4;
            float64 oe5 = df2_oe[5] * a5, oo5 = df2_oo[5] * a5;
            float64 oe6 = df2_oe[6] * a6, oo6 = df2_oo[6] * a6;
            float64 oe7 = df2_oe[7] * a7, oo7 = df2_oo[7] * a7;

            int jp = 0;
#pragma nounroll
            do {
                const float64_pair_t vv = v_convert_bf16_to_f32_all_b(df2_kv[jp]);
                const uchar256 bj = (unsigned char)(0x80u | (unsigned int)jp);
                const float64 w0 = v_f32_shuffle_b(p0, bj, 0, p0);
                const float64 w1 = v_f32_shuffle_b(p1, bj, 0, p1);
                const float64 w2 = v_f32_shuffle_b(p2, bj, 0, p2);
                const float64 w3 = v_f32_shuffle_b(p3, bj, 0, p3);
                const float64 w4 = v_f32_shuffle_b(p4, bj, 0, p4);
                const float64 w5 = v_f32_shuffle_b(p5, bj, 0, p5);
                const float64 w6 = v_f32_shuffle_b(p6, bj, 0, p6);
                const float64 w7 = v_f32_shuffle_b(p7, bj, 0, p7);
                oe0 = v_f32_mac_b(w0, vv.v1, oe0); oo0 = v_f32_mac_b(w0, vv.v2, oo0);
                oe1 = v_f32_mac_b(w1, vv.v1, oe1); oo1 = v_f32_mac_b(w1, vv.v2, oo1);
                oe2 = v_f32_mac_b(w2, vv.v1, oe2); oo2 = v_f32_mac_b(w2, vv.v2, oo2);
                oe3 = v_f32_mac_b(w3, vv.v1, oe3); oo3 = v_f32_mac_b(w3, vv.v2, oo3);
                oe4 = v_f32_mac_b(w4, vv.v1, oe4); oo4 = v_f32_mac_b(w4, vv.v2, oo4);
                oe5 = v_f32_mac_b(w5, vv.v1, oe5); oo5 = v_f32_mac_b(w5, vv.v2, oo5);
                oe6 = v_f32_mac_b(w6, vv.v1, oe6); oo6 = v_f32_mac_b(w6, vv.v2, oo6);
                oe7 = v_f32_mac_b(w7, vv.v1, oe7); oo7 = v_f32_mac_b(w7, vv.v2, oo7);
                ++jp;
            } while (jp < blk_len);
            df2_oe[0] = oe0; df2_oo[0] = oo0; df2_oe[1] = oe1; df2_oo[1] = oo1;
            df2_oe[2] = oe2; df2_oo[2] = oo2; df2_oe[3] = oe3; df2_oo[3] = oo3;
            df2_oe[4] = oe4; df2_oo[4] = oo4; df2_oe[5] = oe5; df2_oo[5] = oo5;
            df2_oe[6] = oe6; df2_oo[6] = oo6; df2_oe[7] = oe7; df2_oo[7] = oo7;
        }

        // Normalize by l and store flat [2048, 8] BF16
#pragma nounroll
        for (int h = 0; h < 8; ++h) {
            const float64 il = dm_rcp(v_f32_max_b(df2_l[h], 1.0e-30f));
            const bfloat128 ob = v_convert_f32_to_bf16_all_b((float64_pair_t){df2_oe[h] * il, df2_oo[h] * il});
            v_bf16_st_tnsr((int5){(h_base + h) << 7, r, 0, 0, 0}, out0, ob);
        }
    }
}

#endif  // DF2_OP == 3

// =============================================================================
// DF2_OP == 4: df2_swiglu_6144
//   SwiGLU on fused gate_up [12288, R] BF16 ([0:6144]=gate, [6144:12288]=up) -> [6144, R] BF16.
//   SRF: int n_slices (3 -> 2048 cols/slice -> 8 * 3 = 24 items across all 24 TPCs!).
//   Grid: dim 1 = item in [0 .. R * n_slices).
// =============================================================================
#if (DF2_OP == 4)

void main(tensor in0, tensor out0, int n_slices) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int I = get_dim_size(out0, 0);  // 6144
    const int slices = (n_slices > 1) ? n_slices : 1;
    const int slice_w = I / slices;       // 2048 for slices=3

    for (int item = start[1]; item < end[1]; ++item) {
        const int r = (slices == 1) ? item : (item / slices);
        const int s = (slices == 1) ? 0    : (item - r * slices);
        const int c_beg = s * slice_w;
        const int c_end = (s == slices - 1) ? I : (c_beg + slice_w);

#pragma nounroll
        for (int c = c_beg; c < c_end; c += 256) {
            const float64_pair_t g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,           r, 0, 0, 0}, in0));
            const float64_pair_t g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 128,     r, 0, 0, 0}, in0));
            const float64_pair_t u0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + c,       r, 0, 0, 0}, in0));
            const float64_pair_t u1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + c + 128, r, 0, 0, 0}, in0));
            float64 s0, s1, s2, s3;
            DM_SILU4_F32(g0.v1, g0.v2, g1.v1, g1.v2, s0, s1, s2, s3);
            v_bf16_st_tnsr((int5){c,       r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b((float64_pair_t){s0 * u0.v1, s1 * u0.v2}));
            v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b((float64_pair_t){s2 * u1.v1, s3 * u1.v2}));
        }
    }
}

#endif  // DF2_OP == 4

// =============================================================================
// DF2_OP == 5: df2_vocab_top16
//   Exact 24-TPC two-stage top-16 over V=248320 BF16 logits for R=7 rows (ZERO V->S!).
//   Strict total order: descending value, ascending global token index tie-breaking (bit-exact with torch.topk!).
//   Stage 0 (stage == 0):
//     Splits [0 .. V) (multiple of 128) into `n_parts` (e.g. 12 -> 162 bfloat128 = 40.5 KiB VLM <= 80 KiB!)
//     Loads partition ONCE from HBM -> VLM, peels exact top-16 -> writes `[16 * n_parts, R]` F32 & I32.
//     Grid: dim 1 = item in [0 .. R * n_parts) (7 * 12 = 84 across 24 TPCs!).
//   Stage 1 (stage == 1):
//     Merges `[M, R]` (`M = 16 * n_parts`, e.g. 192) F32 vals & I32 idx -> final `[16, R]` F32 & I32
//     directly into PCIe-mapped HostMem (zero DMA copy!).
//     Grid: dim 1 = r in [0 .. R) (7 across 7 TPCs!).
// =============================================================================
#if (DF2_OP == 5)

#define DF2_TOPK_MAX_VECS 176
__local__ ushort128 df2_tk_u[DF2_TOPK_MAX_VECS];  // 44 KiB Large-VLM (<= 80 KiB, small_vlm = 0!)

static inline ushort128 df2_tk_bcast_u16(uint64 v) {
    const uint64 d = v | (v << 16);
    return *((const ushort128*)&d);
}

static inline int64 df2_tk_sum_i32(int64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, 0);
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, 0);
    v += v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, 0);
    v += v_i32_shuffle_b(v, m4, 0, 0);
    v += v_i32_shuffle_b(v, m2, 0, 0);
    v += v_i32_shuffle_b(v, m1, 0, 0);
    return v;
}

static inline int64 df2_tk_sum16(short128 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    const int128 wide = convert_short128_to_int128(v, 0);
    return df2_tk_sum_i32(wide.v1 + wide.v2, m4, m2, m1);
}

#define DF2_TK_DG_U16(X, D0, D1, D2, D3, WR, INC)                                                           \
    (*((const ushort128*)&(uint64){v_u32_mov_dual_group_all_b(                                              \
        *((const uint64*)&(X)), DM_ALL_MASK, (D0), (D1), (D2), (D3), (WR), *((const uint64*)&(INC)))}))
#define DF2_TK_SHUF_U16(X, MAP)                                                                             \
    (*((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (MAP), 0, (uchar256)0u)}))

#define DF2_TK_EXACT_TAKE2(IGTA, IEQA, IGTB, IEQB, TKA, TKB) do {                                           \
    const ushort128 eqca_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQA), 0);                                 \
    const ushort128 eqcb_ = v_u16_mov_vb((ushort128)1u, 0, z16, (IEQB), 0);                                 \
    ushort128 psa_ = eqca_, psb_ = eqcb_;                                                                   \
    const ushort128 sa2_  = DF2_TK_SHUF_U16(psa_, sh_r2);                                                   \
    const ushort128 sb2_  = DF2_TK_SHUF_U16(psb_, sh_r2);                                                   \
    psa_ = v_u16_add_vb(psa_, sa2_,  0, psa_, p_ge1, 0);                                                    \
    psb_ = v_u16_add_vb(psb_, sb2_,  0, psb_, p_ge1, 0);                                                    \
    const ushort128 sa4_  = DF2_TK_SHUF_U16(psa_, sh_r4);                                                   \
    const ushort128 sb4_  = DF2_TK_SHUF_U16(psb_, sh_r4);                                                   \
    psa_ = v_u16_add_vb(psa_, sa4_,  0, psa_, p_ge2, 0);                                                    \
    psb_ = v_u16_add_vb(psb_, sb4_,  0, psb_, p_ge2, 0);                                                    \
    const ushort128 sa8_  = DF2_TK_SHUF_U16(psa_, sh_r8);                                                   \
    const ushort128 sb8_  = DF2_TK_SHUF_U16(psb_, sh_r8);                                                   \
    psa_ = v_u16_add_vb(psa_, sa8_,  0, psa_, p_ge4, 0);                                                    \
    psb_ = v_u16_add_vb(psb_, sb8_,  0, psb_, p_ge4, 0);                                                    \
    const ushort128 sa16_ = DF2_TK_SHUF_U16(psa_, sh_r16);                                                  \
    const ushort128 sb16_ = DF2_TK_SHUF_U16(psb_, sh_r16);                                                  \
    psa_ = v_u16_add_vb(psa_, sa16_, 0, psa_, p_ge8, 0);                                                    \
    psb_ = v_u16_add_vb(psb_, sb16_, 0, psb_, p_ge8, 0);                                                    \
    const ushort128 gtota_ = DF2_TK_SHUF_U16(psa_, sh_bcast15);                                             \
    const ushort128 gtotb_ = DF2_TK_SHUF_U16(psb_, sh_bcast15);                                             \
    const ushort128 gswa_ = v_u16_mov_group_b(gtota_, DM_ALL_MASK, DM_SWAP_GRP, 0);                         \
    const ushort128 gswb_ = v_u16_mov_group_b(gtotb_, DM_ALL_MASK, DM_SWAP_GRP, 0);                         \
    psa_ = v_u16_add_vb(psa_, gswa_, 0, psa_, is_g0, 1);                                                    \
    psb_ = v_u16_add_vb(psb_, gswb_, 0, psb_, is_g0, 1);                                                    \
    ushort128 dgta_ = gtota_ + gswa_;                                                                       \
    ushort128 dgtb_ = gtotb_ + gswb_;                                                                       \
    dgta_ += DF2_TK_DG_U16(dgta_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                      \
    dgtb_ += DF2_TK_DG_U16(dgtb_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                      \
    dgta_ += DF2_TK_DG_U16(dgta_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                      \
    dgtb_ += DF2_TK_DG_U16(dgtb_, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), z16);                                      \
    psa_ += DF2_TK_DG_U16(dgta_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                       \
    psb_ += DF2_TK_DG_U16(dgtb_, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), z16);                                       \
    const ushort128 pseqa_ = psa_ - eqca_;                                                                  \
    const ushort128 pseqb_ = psb_ - eqcb_;                                                                  \
    const ushort128 toteqa_ = DF2_TK_DG_U16(dgta_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                     \
    const ushort128 toteqb_ = DF2_TK_DG_U16(dgtb_, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), z16);                     \
    (TKA) = (IGTA) | ((IEQA) & v_u16_cmp_less_b(pseqa_, rem_eq_v));                                         \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteqa_, rem_eq_v - toteqa_, z16);                             \
    (TKB) = (IGTB) | ((IEQB) & v_u16_cmp_less_b(pseqb_, rem_eq_v));                                         \
    rem_eq_v = v_u16_sel_geq_u16_b(rem_eq_v, toteqb_, rem_eq_v - toteqb_, z16);                             \
} while (0)

void main(tensor in0, tensor in1, tensor out0, tensor out1,
          int stage, int n_parts, int vocab_offset, int part_base) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const float64 v_ninf = as_float64((int64)0xff800000);
    const int64 v_imax = (int64)0x7fffffff;
    const uint64 u_lanes = read_lane_id_4b_b();
    const int64 lane64 = as_int64(u_lanes);

    if (stage == 0) {
        // Ultra-fast 8-tile Radix-2 exact top-16 + dual-counter hardware ST_TNSR_SQZ!
        // out0 = [16, P, 7] F32, out1 = [16, P, 7] I32 (coord[0] == 0 always aligned!)
        const int V = get_dim_size(in0, 0);
        const int parts = (n_parts > 1) ? n_parts : 1;
        const int n_vecs_tot = V >> 7;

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
        const ushort128 tr1_14 = (ushort128)0x4000u;
        const ushort128 tr2_14 = (ushort128)0x8000u;
        const ushort128 tr3_14 = (ushort128)0xc000u;
        int sqz_pair = 0;

        for (int item = start[1]; item < end[1]; ++item) {
            const int r = (parts == 1) ? item : (item / parts);
            const int part = (parts == 1) ? 0 : (item - r * parts);

            const int v_beg = (n_vecs_tot * part) / parts;
            const int v_end = (n_vecs_tot * (part + 1)) / parts;
            const int v_cnt = v_end - v_beg;
            const int c_base = v_beg << 7;

            // Pass 0: Load BF16 -> order-preserving U16 into VLM + fuse top-2-bit radix counts!
            short128 f1a = 0, f2a = 0, f3a = 0, f1b = 0, f2b = 0, f3b = 0;
            int t = 0;
#pragma loop_unroll(1)
            for (; t + 1 < v_cnt; t += 2) {
                const bfloat128 lb0 = v_bf16_ld_tnsr_b((int5){c_base + (t << 7),       r, 0, 0, 0}, in0);
                const bfloat128 lb1 = v_bf16_ld_tnsr_b((int5){c_base + ((t + 1) << 7), r, 0, 0, 0}, in0);
                const ushort128 raw0a = *((const ushort128*)&lb0);
                const ushort128 raw1a = *((const ushort128*)&lb1);
                const ushort128 r0 = v_u16_sel_eq_u16_b(raw0a, (unsigned short)0x8000u, z16, raw0a);
                const ushort128 r1 = v_u16_sel_eq_u16_b(raw1a, (unsigned short)0x8000u, z16, raw1a);
                const ushort128 u0 = r0 ^ v_u16_sel_less_u16_b(r0, (unsigned short)0x8000u, (ushort128)0x8000u, (ushort128)0xffffu);
                const ushort128 u1 = r1 ^ v_u16_sel_less_u16_b(r1, (unsigned short)0x8000u, (ushort128)0x8000u, (ushort128)0xffffu);
                df2_tk_u[t + 0] = u0;
                df2_tk_u[t + 1] = u1;
                f1a = v_i16_add_vb(f1a, 1, 0, f1a, v_u16_cmp_geq_b(u0, tr1_14), 0);
                f2a = v_i16_add_vb(f2a, 1, 0, f2a, v_u16_cmp_geq_b(u0, tr2_14), 0);
                f3a = v_i16_add_vb(f3a, 1, 0, f3a, v_u16_cmp_geq_b(u0, tr3_14), 0);
                f1b = v_i16_add_vb(f1b, 1, 0, f1b, v_u16_cmp_geq_b(u1, tr1_14), 0);
                f2b = v_i16_add_vb(f2b, 1, 0, f2b, v_u16_cmp_geq_b(u1, tr2_14), 0);
                f3b = v_i16_add_vb(f3b, 1, 0, f3b, v_u16_cmp_geq_b(u1, tr3_14), 0);
            }
            if (t < v_cnt) {
                const bfloat128 lb0 = v_bf16_ld_tnsr_b((int5){c_base + (t << 7), r, 0, 0, 0}, in0);
                const ushort128 raw0a = *((const ushort128*)&lb0);
                const ushort128 r0 = v_u16_sel_eq_u16_b(raw0a, (unsigned short)0x8000u, z16, raw0a);
                const ushort128 u0 = r0 ^ v_u16_sel_less_u16_b(r0, (unsigned short)0x8000u, (ushort128)0x8000u, (ushort128)0xffffu);
                df2_tk_u[t] = u0;
                f1a = v_i16_add_vb(f1a, 1, 0, f1a, v_u16_cmp_geq_b(u0, tr1_14), 0);
                f2a = v_i16_add_vb(f2a, 1, 0, f2a, v_u16_cmp_geq_b(u0, tr2_14), 0);
                f3a = v_i16_add_vb(f3a, 1, 0, f3a, v_u16_cmp_geq_b(u0, tr3_14), 0);
            }

            uint64 threshold = 0;
            threshold = v_u32_sel_geq_i32_b(df2_tk_sum16(f1a + f1b, m4, m2, m1), 16, (uint64)0x4000u, threshold);
            threshold = v_u32_sel_geq_i32_b(df2_tk_sum16(f2a + f2b, m4, m2, m1), 16, (uint64)0x8000u, threshold);
            threshold = v_u32_sel_geq_i32_b(df2_tk_sum16(f3a + f3b, m4, m2, m1), 16, (uint64)0xc000u, threshold);

            // Stage 2: 8-tile unrolled 4-accumulator Radix-2 over bits 13..0 (fastest on Card 6!)
#pragma loop_unroll(1)
            for (int bit = 13; bit >= 0; --bit) {
                const uint64 cand = threshold | ((uint64)1u << bit);
                const ushort128 tr = df2_tk_bcast_u16(cand);
                short128 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                int ti = 0;
#pragma loop_unroll(1)
                for (; ti + 7 < v_cnt; ti += 8) {
                    c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(df2_tk_u[ti + 0], tr), 0);
                    c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(df2_tk_u[ti + 1], tr), 0);
                    c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(df2_tk_u[ti + 2], tr), 0);
                    c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(df2_tk_u[ti + 3], tr), 0);
                    c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(df2_tk_u[ti + 4], tr), 0);
                    c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(df2_tk_u[ti + 5], tr), 0);
                    c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(df2_tk_u[ti + 6], tr), 0);
                    c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(df2_tk_u[ti + 7], tr), 0);
                }
#pragma loop_unroll(1)
                for (; ti < v_cnt; ++ti) {
                    c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(df2_tk_u[ti], tr), 0);
                }
                const int64 cnt = df2_tk_sum16((c0 + c1) + (c2 + c3), m4, m2, m1);
                threshold = v_u32_sel_geq_i32_b(cnt, 16, cand, threshold);
            }

            // Stage 3a: Count strictly greater -> exact rem_eq = 16 - gt_sum
            const ushort128 th16 = df2_tk_bcast_u16(threshold);
            short128 g0 = 0, g1 = 0, g2 = 0, g3 = 0;
            int ct = 0;
#pragma loop_unroll(1)
            for (; ct + 3 < v_cnt; ct += 4) {
                g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(df2_tk_u[ct + 0], th16), 0);
                g1 = v_i16_add_vb(g1, 1, 0, g1, v_u16_cmp_grt_b(df2_tk_u[ct + 1], th16), 0);
                g2 = v_i16_add_vb(g2, 1, 0, g2, v_u16_cmp_grt_b(df2_tk_u[ct + 2], th16), 0);
                g3 = v_i16_add_vb(g3, 1, 0, g3, v_u16_cmp_grt_b(df2_tk_u[ct + 3], th16), 0);
            }
#pragma loop_unroll(1)
            for (; ct < v_cnt; ++ct) {
                g0 = v_i16_add_vb(g0, 1, 0, g0, v_u16_cmp_grt_b(df2_tk_u[ct], th16), 0);
            }
            const int64 gt_sum = df2_tk_sum16((g0 + g1) + (g2 + g3), m4, m2, m1);
            const uint64 rem_eq_32 = (uint64)v_i32_max_b((int64)16 - gt_sum, (int64)0);
            ushort128 rem_eq_v = df2_tk_bcast_u16(rem_eq_32);

            // Stage 3b: Dual-counter hardware ST_TNSR_SQZ (out0=vals F32, out1=global idx I32) at {0, part_base+part, r}!
            const int sp = (sqz_pair++) & 1;
            const int5 dst_c = (int5){0, part_base + part, r, 0, 0};
            if (sp == 0) { reset_sqz_cntr(0, 0); reset_sqz_cntr(1, 0); }
            else         { reset_sqz_cntr(2, 0); reset_sqz_cntr(3, 0); }

#pragma loop_unroll(1)
            for (int et = 0; et < v_cnt; et += 2) {
                const ushort128 kva = df2_tk_u[et];
                const bool128 igta = v_u16_cmp_grt_b(kva, th16);
                const bool128 ieqa = v_u16_cmp_eq_b(kva, th16);
                ushort128 kvb = z16;
                bool128 igtb = (bool128)0, ieqb = (bool128)0;
                if (et + 1 < v_cnt) {
                    kvb  = df2_tk_u[et + 1];
                    igtb = v_u16_cmp_grt_b(kvb, th16);
                    ieqb = v_u16_cmp_eq_b(kvb, th16);
                }
                bool128 tka, tkb;
                DF2_TK_EXACT_TAKE2(igta, ieqa, igtb, ieqb, tka, tkb);
                const short128 m16a = v_i16_mov_vb((short128)-1, 0, (short128)0, tka, 0);
                const short128 m16b = v_i16_mov_vb((short128)-1, 0, (short128)0, tkb, 0);
                const int128 m32a = convert_short128_to_int128(m16a, SW_LINEAR);
                const int128 m32b = convert_short128_to_int128(m16b, SW_LINEAR);
                const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&m32a.v1), (char256)0);
                const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&m32a.v2), (char256)0);
                const bool256 b2 = v_i8_cmp_neq_b(*((const char256*)&m32b.v1), (char256)0);
                const bool256 b3 = v_i8_cmp_neq_b(*((const char256*)&m32b.v2), (char256)0);

                // Reconstruct exact F32 values linearly from U16 keys!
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

    // ---- Stage 1: Exact merge of M = get_dim_size(in0, 0) partial (val, idx) -> top-16 ----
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

#endif  // DF2_OP == 5

// =============================================================================
// DF2_OP == 6: df2_conv_fin_res_norm
//   Fused DFlashGroupedConv.finish (side=1, k=2, g=16, B=8) + residual add + 1-centered RMSNorm!
//   Eliminates 10 TPC dispatches, 10 SOB barriers, and 160 TPC monitors across the 5 layers.
//   Bit-exact with unfused df2_grouped_conv(side=1) -> BF16 -> residual add -> BF16 -> df2_rmsnorm_1c!
//   Tensors (7):
//     0 in0   z           [2048, 8]    BF16 (o_proj or down_proj output)
//     1 in1   base_kernel [2048, 2, 2] F32  (side=1 plane read)
//     2 in2   delta_all   [512, 8]     BF16 (cols [256..511] = side=1 tap0/tap1)
//     3 in3   res_in      [2048, 8]    BF16 (residual stream x or r)
//     4 in4   norm_w      [2048]       F32  (1-centered post_norm / next_in_norm / final norm)
//     5 out0  norm_out    [2048, 8]    BF16
//     6 out1  res_out     [2048, 8]    BF16 (r or x; may alias res_in)
//   SRFs (1): float eps.
//   Grid: dim 1 = j in [0 .. 8) (8 TPCs, 1 full row of 2048 cols per TPC!).
// =============================================================================
#if (DF2_OP == 6)

__local__ bfloat128 df2_crn_buf[16];  // 4 KiB VLM (2048 BF16 elements)

#define DF2_CFN_256(DG_SRC, COL_OFF) do {                                                               \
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
    if (j >= 1) {                                                                                       \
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
    const bfloat128 c0_ = df2_f32_pair_to_bf16_hw(o0_, o1_);                                            \
    const bfloat128 c1_ = df2_f32_pair_to_bf16_hw(o2_, o3_);                                            \
    const float64_pair_t fc0_ = v_convert_bf16_to_f32_all_b(c0_);                                       \
    const float64_pair_t fc1_ = v_convert_bf16_to_f32_all_b(c1_);                                       \
    const float64_pair_t fr0_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){cb_,       j, 0, 0, 0}, in3)); \
    const float64_pair_t fr1_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){cb_ + 128, j, 0, 0, 0}, in3)); \
    const bfloat128 rb0_ = v_convert_f32_to_bf16_all_b((float64_pair_t){fr0_.v1 + fc0_.v1, fr0_.v2 + fc0_.v2}); \
    const bfloat128 rb1_ = v_convert_f32_to_bf16_all_b((float64_pair_t){fr1_.v1 + fc1_.v1, fr1_.v2 + fc1_.v2}); \
    v_bf16_st_tnsr((int5){cb_,       j, 0, 0, 0}, out1, rb0_);                                          \
    v_bf16_st_tnsr((int5){cb_ + 128, j, 0, 0, 0}, out1, rb1_);                                          \
    df2_crn_buf[t0_]     = rb0_;                                                                        \
    df2_crn_buf[t0_ + 1] = rb1_;                                                                        \
    const float64_pair_t f0_ = v_convert_bf16_to_f32_all_b(rb0_);                                       \
    const float64_pair_t f1_ = v_convert_bf16_to_f32_all_b(rb1_);                                       \
    mx = v_f32_max_b(mx, v_f32_max_b(v_f32_max_b(v_f32_abs_b(f0_.v1), v_f32_abs_b(f0_.v2)),             \
                                     v_f32_max_b(v_f32_abs_b(f1_.v1), v_f32_abs_b(f1_.v2))));           \
} while (0)

void main(tensor in0, tensor in1, tensor in2, tensor in3, tensor in4,
          tensor out0, tensor out1, float eps) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const uint64 raw_lid = read_lane_id_4b_b();
    const int64 lane_bit3 = as_int64(raw_lid & 8u);
    const uint64 dg_id = (raw_lid >> 4) & 3u;
    const uint64 m0123_u = (dg_id | 0x80u) * 0x01010101u;
    const uint64 m4567_u = ((dg_id + 4u) | 0x80u) * 0x01010101u;
    const uchar256 m0123 = *((const uchar256*)&m0123_u);
    const uchar256 m4567 = *((const uchar256*)&m4567_u);
    const float inv_d = 1.0f / 2048.0f;

    for (int j = start[1]; j < end[1]; ++j) {
        const float128 dt0 = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){256, j, 0, 0, 0}, in2), SW_LINEAR);
        float128 dt1 = {{0}, {0}};
        if (j >= 1) {
            dt1 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){384, j, 0, 0, 0}, in2), SW_LINEAR);
        }

        float64 mx = 0.0f;
#pragma nounroll
        for (int hf = 0; hf < 2; ++hf) {
            const int col_base = hf << 10;
            const float64 d64_t0 = hf ? dt0.v2 : dt0.v1;
            const float64 d64_t1 = hf ? dt1.v2 : dt1.v1;
            DF2_CFN_256(0, col_base +   0);
            DF2_CFN_256(1, col_base + 256);
            DF2_CFN_256(2, col_base + 512);
            DF2_CFN_256(3, col_base + 768);
        }

        const float64 mx_row = dm_row_max(mx);
        const bool64 is_big = v_f32_cmp_grt_b(mx_row, 1.0e15f);
        const float64 sc_in = v_f32_mov_vb(dm_rcp(mx_row), 0, (float64)1.0f, is_big, 0);

        float64 sq0 = 0.0f, sq1 = 0.0f;
#pragma nounroll
        for (int t = 0; t < 16; t += 2) {
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(df2_crn_buf[t]);
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(df2_crn_buf[t + 1]);
            const float64 a0 = f0.v1 * sc_in, b0 = f0.v2 * sc_in;
            const float64 a1 = f1.v1 * sc_in, b1 = f1.v2 * sc_in;
            sq0 = v_f32_mac_b(a0, a0, v_f32_mac_b(b0, b0, sq0));
            sq1 = v_f32_mac_b(a1, a1, v_f32_mac_b(b1, b1, sq1));
        }
        const float64 sum_sq = dm_row_sum(sq0 + sq1);
        const float64 rrms_eff = dm_rsqrt(sum_sq * inv_d + (eps * sc_in) * sc_in) * sc_in;

#pragma nounroll
        for (int t = 0; t < 16; ++t) {
            const int off = t << 7;
            const float128 fl = convert_bfloat128_to_float128(df2_crn_buf[t], SW_LINEAR);
            const float64 w0 = v_f32_ld_tnsr_b((int5){off,      0, 0, 0, 0}, in4);
            const float64 w1 = v_f32_ld_tnsr_b((int5){off + 64, 0, 0, 0, 0}, in4);
            const float64 y0 = (fl.v1 * rrms_eff) * w0;
            const float64 y1 = (fl.v2 * rrms_eff) * w1;
            v_bf16_st_tnsr((int5){off, j, 0, 0, 0}, out0, df2_f32_pair_to_bf16_hw(y0, y1));
        }
    }
}

#endif  // DF2_OP == 6

// =============================================================================
// DF2_OP == 7: df2_flash_gqa_split
//   24-TPC Block-64 4-Query-Shared Split-KV FlashGQA D=128 Phase 1!
//   Grid: 24 items = 2 kvg x 2 q_halves (4 queries x 8 heads = 32 Q rows) x 6 KV splits!
//   - 4x less KV HBM reads vs 16-TPC per-query kernel (only 2x KV cache total = 2 MiB @ ctx=2048!)
//   - Full 64-lane Block-64 online softmax (100% vector lane utilization, 8x fewer softmax rescalings!)
//   - 4-row PV accumulation (only 18 VRF regs live -> ZERO VRF spills!)
//   - Total VLM = 64 KiB <= 80 KiB Large-VLM (`small_vlm == 0`)!
//   Tensors (6):
//     0 in0   q_in    [128, 16, 8]      BF16
//     1 in1   k_cache [128, kv_cap, 2]  BF16
//     2 in2   v_cache [128, kv_cap, 2]  BF16
//     3 out0  part_o  [128, 6, 16, 8]   F32  ([0..63]=even 64, [64..127]=odd 64)
//     4 out1  part_m  [6, 16, 8]        F32
//     5 out2  part_l  [6, 16, 8]        F32
//   SRFs (4): float scale, int pos_L, int kv_mask, int win_size.
// =============================================================================
#if (DF2_OP == 7)

__local__ bfloat128 df2_sp_q[32];    //  8 KiB (4 queries x 8 heads)
__local__ bfloat128 df2_sp_kv[64];   // 16 KiB (64 K then reused for 64 V!)
__local__ float64   df2_sp_oe[32];   //  8 KiB
__local__ float64   df2_sp_oo[32];   //  8 KiB
__local__ float64   df2_sp_m[32];    //  8 KiB
__local__ float64   df2_sp_l[32];    //  8 KiB
__local__ float64   df2_sp_p[32];    //  8 KiB
__local__ float64   df2_sp_oct_a[8]; //  2 KiB
__local__ float64   df2_sp_oct_b[8]; //  2 KiB  (total 68 KiB <= 80 KiB Large-VLM!)

#define DF2_SP_EXP2_2(X0, X1, O0, O1) do {                                                              \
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

#define DF2_SP_RMAX2(V0, V1, O0, O1) do {                                                               \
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

#define DF2_SP_RSUM2(V0, V1, O0, O1) do {                                                               \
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

static inline float64_pair_t df2_sp_dot4_2q(const bfloat128 qa, const bfloat128 qb, int kbase) {
    const float128 p0a = v_bf16_mul_acc32_b(qa, df2_sp_kv[kbase + 0], 0);
    const float128 p0b = v_bf16_mul_acc32_b(qb, df2_sp_kv[kbase + 0], 0);
    const float128 p1a = v_bf16_mul_acc32_b(qa, df2_sp_kv[kbase + 1], 0);
    const float128 p1b = v_bf16_mul_acc32_b(qb, df2_sp_kv[kbase + 1], 0);

    const float64 d0a = p0a.v1 + p0a.v2, d0b = p0b.v1 + p0b.v2;
    const float64 d1a = p1a.v1 + p1a.v2, d1b = p1b.v1 + p1b.v2;
    const float64 a0a = v_f32_mov_dual_group_all_b(d1a, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d0a)
                      + v_f32_mov_dual_group_all_b(d0a, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d1a);
    const float64 a0b = v_f32_mov_dual_group_all_b(d1b, DM_ALL_MASK, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), d0b)
                      + v_f32_mov_dual_group_all_b(d0b, DM_ALL_MASK, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), d1b);

    const float128 p2a = v_bf16_mul_acc32_b(qa, df2_sp_kv[kbase + 2], 0);
    const float128 p2b = v_bf16_mul_acc32_b(qb, df2_sp_kv[kbase + 2], 0);
    const float128 p3a = v_bf16_mul_acc32_b(qa, df2_sp_kv[kbase + 3], 0);
    const float128 p3b = v_bf16_mul_acc32_b(qb, df2_sp_kv[kbase + 3], 0);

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

static inline float64 df2_sp_combine_oct(float64 q0, float64 q1, int64 lane_bit3) {
    const float64 t0 = v_f32_sel_eq_i32_b(lane_bit3, 0, q0, q1);
    const float64 t1 = v_f32_sel_eq_i32_b(lane_bit3, 0, q1, q0);
    return t0 + v_f32_mov_group_b(t1, DM_ALL_MASK, DM_SWAP_GRP, t1);
}

static inline float64 df2_sp_combine_shuf(
    float64 a0, float64 a1, int64 lane_bit, int64 lane_bit3, uchar256 mask)
{
    const float64 t0 = v_f32_sel_eq_i32_b(lane_bit, 0, a0, a1);
    const float64 t1 = v_f32_sel_eq_i32_b(lane_bit, 0, a1, a0);
    // Gaudi2 shuffle.f32 reads only Group 0 (lanes 0..7) of each 16-lane DG -> swap Group 1 -> Group 0 for s_g1!
    const float64 s_g0 = v_f32_shuffle_b(t1, mask, 0, t1);
    const float64 t1_sw = v_f32_mov_group_b(t1, DM_ALL_MASK, DM_SWAP_GRP, t1);
    const float64 s_g1 = v_f32_shuffle_b(t1_sw, mask, 0, t1_sw);
    return t0 + v_f32_sel_eq_i32_b(lane_bit3, 0, s_g0, s_g1);
}

static inline float64 df2_sp_reduce_oct8(
    const __local__ float64* oct,
    int64 lane_bit3, int64 lane_bit2, int64 lane_bit1, int64 lane_bit0,
    uchar256 m4, uchar256 m2, uchar256 m1)
{
    const float64 h0 = df2_sp_combine_shuf(oct[0], oct[1], lane_bit2, lane_bit3, m4);
    const float64 h1 = df2_sp_combine_shuf(oct[2], oct[3], lane_bit2, lane_bit3, m4);
    const float64 h2 = df2_sp_combine_shuf(oct[4], oct[5], lane_bit2, lane_bit3, m4);
    const float64 h3 = df2_sp_combine_shuf(oct[6], oct[7], lane_bit2, lane_bit3, m4);
    const float64 v0 = df2_sp_combine_shuf(h0, h1, lane_bit1, lane_bit3, m2);
    const float64 v1 = df2_sp_combine_shuf(h2, h3, lane_bit1, lane_bit3, m2);
    return df2_sp_combine_shuf(v0, v1, lane_bit0, lane_bit3, m1);
}

// Accumulate up to 64 keys into 4 rows (oe0..3, oo0..3) using 1-cycle DG rotation (compact .text, 0 spills!)

void main(tensor in0, tensor in1, tensor in2,
          tensor out0, tensor out1, tensor out2,
          float scale, int pos_L, int kv_mask, int win_size) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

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
    // Exact bijection of 64-key butterfly reduce: lane -> key offset in [0..63] (use sel_eq to avoid LLVM bitreverse!)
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

    // Global key range across all 8 queries [pos_L .. pos_L + 7]
    int g_beg = pos_L - (win_size - 1);
    if (g_beg < 0) g_beg = 0;
    const int g_end = pos_L + 8;
    const int g_len = g_end - g_beg;

    for (int item = start[1]; item < end[1]; ++item) {
        // item in [0..23] -> kvg in {0,1}, q_half in {0,1}, sp in {0..5} (zero divides, zero i1!)
        int kvg = 0;
        int rem12 = item;
        if (rem12 >= 12) { kvg = 1; rem12 -= 12; }
        int q_half = 0;
        int sp = rem12;
        if (sp >= 6) { q_half = 1; sp -= 6; }

        const int r_base = q_half << 2;  // 0 or 4
        const int h_base = kvg << 3;     // 0 or 8

        const int sp_beg = g_beg + (g_len * sp) / 6;
        const int sp_end = g_beg + (g_len * (sp + 1)) / 6;
        const int sp_len = sp_end - sp_beg;

        // Preload 32 Q vectors (4 queries x 8 heads) & zero partial accumulators
#pragma nounroll
        for (int qr = 0; qr < 4; ++qr) {
            const int r = r_base + qr;
#pragma nounroll
            for (int h = 0; h < 8; ++h) {
                const int qi = (qr << 3) | h;
                df2_sp_q[qi]  = v_bf16_ld_tnsr_b((int5){0, h_base + h, r, 0, 0}, in0);
                df2_sp_oe[qi] = z0;
                df2_sp_oo[qi] = z0;
                df2_sp_m[qi]  = neg_m;
                df2_sp_l[qi]  = z0;
            }
        }

        // Block-64 shared-KV main loop
#pragma nounroll
        for (int off = 0; off < sp_len; off += 64) {
            const int t = sp_beg + off;
            int tile_len = sp_len - off;
            if (tile_len > 64) tile_len = 64;
            const int n_blk8 = (tile_len + 7) >> 3;

            // Load tile K vectors (pipelined 8-wide per sub-block!)
#pragma nounroll
            for (int b = 0; b < n_blk8; ++b) {
                const int kb = b << 3;
                if (kb + 8 <= tile_len) {
                    const int tb = t + kb;
                    const bfloat128 k0 = v_bf16_ld_tnsr_b((int5){0, (tb + 0) & kv_mask, kvg, 0, 0}, in1);
                    const bfloat128 k1 = v_bf16_ld_tnsr_b((int5){0, (tb + 1) & kv_mask, kvg, 0, 0}, in1);
                    const bfloat128 k2 = v_bf16_ld_tnsr_b((int5){0, (tb + 2) & kv_mask, kvg, 0, 0}, in1);
                    const bfloat128 k3 = v_bf16_ld_tnsr_b((int5){0, (tb + 3) & kv_mask, kvg, 0, 0}, in1);
                    const bfloat128 k4 = v_bf16_ld_tnsr_b((int5){0, (tb + 4) & kv_mask, kvg, 0, 0}, in1);
                    const bfloat128 k5 = v_bf16_ld_tnsr_b((int5){0, (tb + 5) & kv_mask, kvg, 0, 0}, in1);
                    const bfloat128 k6 = v_bf16_ld_tnsr_b((int5){0, (tb + 6) & kv_mask, kvg, 0, 0}, in1);
                    const bfloat128 k7 = v_bf16_ld_tnsr_b((int5){0, (tb + 7) & kv_mask, kvg, 0, 0}, in1);
                    df2_sp_kv[kb + 0] = k0; df2_sp_kv[kb + 1] = k1; df2_sp_kv[kb + 2] = k2; df2_sp_kv[kb + 3] = k3;
                    df2_sp_kv[kb + 4] = k4; df2_sp_kv[kb + 5] = k5; df2_sp_kv[kb + 6] = k6; df2_sp_kv[kb + 7] = k7;
                } else {
#pragma nounroll
                    for (int j = 0; j < 8; ++j) {
                        const int jj = kb + j;
                        const int tj = (jj < tile_len) ? (t + jj) : t;
                        df2_sp_kv[jj] = v_bf16_ld_tnsr_b((int5){0, tj & kv_mask, kvg, 0, 0}, in1);
                    }
                }
            }

            // Q @ K^T (64-key butterfly transpose-reduce, ZERO un-permutation!) + Block-64 Online Softmax
            const int64 t_vec = (int64)t + k_perm;
#pragma nounroll
            for (int qr = 0; qr < 4; ++qr) {
                const int q_pos = pos_L + r_base + qr;
                int k_beg_r = q_pos + 1 - win_size;
                if (k_beg_r < 0) k_beg_r = 0;
                const bool64 mask_r = v_i32_cmp_geq_b(t_vec, k_beg_r)
                                    & v_i32_cmp_leq_b(t_vec, q_pos)
                                    & v_i32_cmp_less_b(t_vec, sp_end);

#pragma nounroll
                for (int hg = 0; hg < 4; ++hg) {
                    const int q0 = (qr << 3) | (hg << 1);
                    const bfloat128 bq0 = df2_sp_q[q0 + 0], bq1 = df2_sp_q[q0 + 1];

#pragma nounroll
                    for (int b = 0; b < 8; ++b) {
                        if (b < n_blk8) {
                            const int kb = b << 3;
                            const float64_pair_t qa = df2_sp_dot4_2q(bq0, bq1, kb);
                            const float64_pair_t qb = df2_sp_dot4_2q(bq0, bq1, kb + 4);
                            df2_sp_oct_a[b] = df2_sp_combine_oct(qa.v1, qb.v1, lane_bit3);
                            df2_sp_oct_b[b] = df2_sp_combine_oct(qa.v2, qb.v2, lane_bit3);
                        } else {
                            df2_sp_oct_a[b] = z0;
                            df2_sp_oct_b[b] = z0;
                        }
                    }
                    float64 s0 = df2_sp_reduce_oct8(df2_sp_oct_a, lane_bit3, lane_bit2, lane_bit1, lane_bit0, m4, m2, m1);
                    float64 s1 = df2_sp_reduce_oct8(df2_sp_oct_b, lane_bit3, lane_bit2, lane_bit1, lane_bit0, m4, m2, m1);

                    s0 = v_f32_mov_vb(s0 * kl, 0, neg_m, mask_r, 0);
                    s1 = v_f32_mov_vb(s1 * kl, 0, neg_m, mask_r, 0);

                    float64 mb0, mb1;
                    DF2_SP_RMAX2(s0, s1, mb0, mb1);

                    const float64 om0 = df2_sp_m[q0 + 0], om1 = df2_sp_m[q0 + 1];
                    const float64 nm0 = v_f32_max_b(om0, mb0), nm1 = v_f32_max_b(om1, mb1);
                    df2_sp_m[q0 + 0] = nm0; df2_sp_m[q0 + 1] = nm1;

                    float64 a0, a1;
                    DF2_SP_EXP2_2(om0 - nm0, om1 - nm1, a0, a1);

                    float64 p0, p1;
                    DF2_SP_EXP2_2(s0 - nm0, s1 - nm1, p0, p1);
                    // Force masked lanes to exact 0.0f (prevents 0*exp2(neg_m - neg_m) = 1.0 on empty tiles!)
                    p0 = v_f32_mov_vb(p0, 0, z0, mask_r, 0);
                    p1 = v_f32_mov_vb(p1, 0, z0, mask_r, 0);

                    df2_sp_p[q0 + 0] = p0; df2_sp_p[q0 + 1] = p1;

                    float64 lb0, lb1;
                    DF2_SP_RSUM2(p0, p1, lb0, lb1);
                    df2_sp_l[q0 + 0] = v_f32_mac_b(df2_sp_l[q0 + 0], a0, lb0);
                    df2_sp_l[q0 + 1] = v_f32_mac_b(df2_sp_l[q0 + 1], a1, lb1);

                    df2_sp_oe[q0 + 0] *= a0; df2_sp_oo[q0 + 0] *= a0;
                    df2_sp_oe[q0 + 1] *= a1; df2_sp_oo[q0 + 1] *= a1;
                }
            }

            // Load tile V vectors in EXACT k_perm lane order (8-wide pipelined -> matches p[0..63] with ZERO un-permute!)
#pragma nounroll
            for (int b = 0; b < 8; ++b) {
                const int kb = b << 3;
                const int kv_base = ((b & 1) << 2) | (b >> 1);
                if (tile_len == 64) {
                    const int tb = t + kv_base;
                    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0, (tb +  0) & kv_mask, kvg, 0, 0}, in2);
                    const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){0, (tb + 32) & kv_mask, kvg, 0, 0}, in2);
                    const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){0, (tb + 16) & kv_mask, kvg, 0, 0}, in2);
                    const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){0, (tb + 48) & kv_mask, kvg, 0, 0}, in2);
                    const bfloat128 v4 = v_bf16_ld_tnsr_b((int5){0, (tb +  8) & kv_mask, kvg, 0, 0}, in2);
                    const bfloat128 v5 = v_bf16_ld_tnsr_b((int5){0, (tb + 40) & kv_mask, kvg, 0, 0}, in2);
                    const bfloat128 v6 = v_bf16_ld_tnsr_b((int5){0, (tb + 24) & kv_mask, kvg, 0, 0}, in2);
                    const bfloat128 v7 = v_bf16_ld_tnsr_b((int5){0, (tb + 56) & kv_mask, kvg, 0, 0}, in2);
                    df2_sp_kv[kb + 0] = v0; df2_sp_kv[kb + 1] = v1; df2_sp_kv[kb + 2] = v2; df2_sp_kv[kb + 3] = v3;
                    df2_sp_kv[kb + 4] = v4; df2_sp_kv[kb + 5] = v5; df2_sp_kv[kb + 6] = v6; df2_sp_kv[kb + 7] = v7;
                } else {
                    const int o0 = kv_base +  0, o1 = kv_base + 32, o2 = kv_base + 16, o3 = kv_base + 48;
                    const int o4 = kv_base +  8, o5 = kv_base + 40, o6 = kv_base + 24, o7 = kv_base + 56;
                    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0, ((o0 < tile_len) ? (t + o0) : t) & kv_mask, kvg, 0, 0}, in2);
                    const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){0, ((o1 < tile_len) ? (t + o1) : t) & kv_mask, kvg, 0, 0}, in2);
                    const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){0, ((o2 < tile_len) ? (t + o2) : t) & kv_mask, kvg, 0, 0}, in2);
                    const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){0, ((o3 < tile_len) ? (t + o3) : t) & kv_mask, kvg, 0, 0}, in2);
                    const bfloat128 v4 = v_bf16_ld_tnsr_b((int5){0, ((o4 < tile_len) ? (t + o4) : t) & kv_mask, kvg, 0, 0}, in2);
                    const bfloat128 v5 = v_bf16_ld_tnsr_b((int5){0, ((o5 < tile_len) ? (t + o5) : t) & kv_mask, kvg, 0, 0}, in2);
                    const bfloat128 v6 = v_bf16_ld_tnsr_b((int5){0, ((o6 < tile_len) ? (t + o6) : t) & kv_mask, kvg, 0, 0}, in2);
                    const bfloat128 v7 = v_bf16_ld_tnsr_b((int5){0, ((o7 < tile_len) ? (t + o7) : t) & kv_mask, kvg, 0, 0}, in2);
                    df2_sp_kv[kb + 0] = v0; df2_sp_kv[kb + 1] = v1; df2_sp_kv[kb + 2] = v2; df2_sp_kv[kb + 3] = v3;
                    df2_sp_kv[kb + 4] = v4; df2_sp_kv[kb + 5] = v5; df2_sp_kv[kb + 6] = v6; df2_sp_kv[kb + 7] = v7;
                }
            }

            // 4-row zero-spill PV accumulation across all 8 groups of 4 rows
#pragma nounroll
            for (int g = 0; g < 8; ++g) {
                const int q0 = g << 2;
                float64 oe0 = df2_sp_oe[q0 + 0], oo0 = df2_sp_oo[q0 + 0];
                float64 oe1 = df2_sp_oe[q0 + 1], oo1 = df2_sp_oo[q0 + 1];
                float64 oe2 = df2_sp_oe[q0 + 2], oo2 = df2_sp_oo[q0 + 2];
                float64 oe3 = df2_sp_oe[q0 + 3], oo3 = df2_sp_oo[q0 + 3];
                float64 p0 = df2_sp_p[q0 + 0], p1 = df2_sp_p[q0 + 1];
                float64 p2 = df2_sp_p[q0 + 2], p3 = df2_sp_p[q0 + 3];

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
                                const float64_pair_t va = v_convert_bf16_to_f32_all_b(df2_sp_kv[kb8 + ll]);
                                const float64_pair_t vb = v_convert_bf16_to_f32_all_b(df2_sp_kv[kb8 + ll + 1]);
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
                                const float64_pair_t va = v_convert_bf16_to_f32_all_b(df2_sp_kv[kb8 + ll]);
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

                df2_sp_oe[q0 + 0] = oe0; df2_sp_oo[q0 + 0] = oo0;
                df2_sp_oe[q0 + 1] = oe1; df2_sp_oo[q0 + 1] = oo1;
                df2_sp_oe[q0 + 2] = oe2; df2_sp_oo[q0 + 2] = oo2;
                df2_sp_oe[q0 + 3] = oe3; df2_sp_oo[q0 + 3] = oo3;
            }
        }

        // Write partial outputs (even/odd F32 layout + m + l) to SRAM
#pragma nounroll
        for (int qr = 0; qr < 4; ++qr) {
            const int r = r_base + qr;
#pragma nounroll
            for (int h = 0; h < 8; ++h) {
                const int qi = (qr << 3) | h;
                const int ha = h_base + h;
                v_f32_st_tnsr((int5){0,  sp, ha, r, 0}, out0, df2_sp_oe[qi]);
                v_f32_st_tnsr((int5){64, sp, ha, r, 0}, out0, df2_sp_oo[qi]);
                v_f32_st_tnsr_partial((int5){sp, ha, r, 0, 0}, out1, df2_sp_m[qi], 0, 0);
                v_f32_st_tnsr_partial((int5){sp, ha, r, 0, 0}, out2, df2_sp_l[qi], 0, 0);
            }
        }
    }
}

#endif  // DF2_OP == 7

// =============================================================================
// DF2_OP == 8: df2_flash_gqa_merge
//   16-TPC exact LSE merge across `n_splits` (<= 8, e.g. 6) -> flat o_bf16 [2048, 8]!
//   Tensors (4):
//     0 in0   part_o  [128, n_splits, 16, 8] F32 (even/odd layout from df2_flash_gqa_split)
//     1 in1   part_m  [n_splits, 16, 8]      F32
//     2 in2   part_l  [n_splits, 16, 8]      F32
//     3 out0  o_bf16  [2048, 8]              BF16
//   SRFs (1): int n_splits (6).
//   Grid: dim 1 = item in [0 .. 16) (r = item & 7, kvg = item >> 3 -> 16 TPCs!).
// =============================================================================
#if (DF2_OP == 8)

static inline float64 df2_mg_exp2(float64 x) {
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
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const float64 z0 = 0.0f;
    const float64 neg_m = -1.0e30f;
    const uint64 raw_lid = read_lane_id_4b_b();
    const int64 lane64 = as_int64(raw_lid);
    const int64 lane_bit3 = as_int64(raw_lid & 8u);
    const bool64 valid_sp = v_i32_cmp_less_b(lane64, n_splits);

    for (int item = start[1]; item < end[1]; ++item) {
        const int r = item & 7;
        const int kvg = item >> 3;
        const int h_base = kvg << 3;

#pragma nounroll
        for (int h = 0; h < 8; ++h) {
            const int ha = h_base + h;
            const float64 m_raw = v_f32_ld_tnsr_partial_b((int5){0, ha, r, 0, 0}, in1, n_splits - 1, 0, 0, neg_m);
            const float64 l_raw = v_f32_ld_tnsr_partial_b((int5){0, ha, r, 0, 0}, in2, n_splits - 1, 0, 0, z0);
            const float64 lv = v_f32_mov_vb(l_raw, 0, z0,    valid_sp, 0);
            const float64 mv = v_f32_sel_grt_f32_b(lv, z0, v_f32_mov_vb(m_raw, 0, neg_m, valid_sp, 0), neg_m);

            const float64 mmax = dm_row_max(mv);
            const float64 w_raw = df2_mg_exp2(mv - mmax);
            const float64 wv = v_f32_sel_grt_f32_b(lv, z0, w_raw, z0);
            const float64 l_tot = dm_row_sum(lv * wv);
            const float64 inv_l = dm_rcp(v_f32_max_b(l_tot, 1.0e-30f));

            // Replicate group 0 (lanes 0..7) of wv to all 8 groups for 1-cycle per-split shuffle broadcast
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

#endif  // DF2_OP == 8

// =============================================================================
// DF2_OP == 9: df2_mme_gather_d128.o
//   24-TPC gather of Ck ring-cache KV tokens [k_base .. k_base + Ck - 1] from HBM -> contiguous SRAM
//   + load-balanced transpose of q_rot [128, 16, 8] -> s_q_grp [128, 8, 8, 2] for MME Q8_K{512,1024,2048}.
//   Tensors (6):
//     in0  q_rot    [128, 16, 8] BF16 (SRAM)
//     in1  k_cache  [128, kv_cap, 2] BF16 (HBM)
//     in2  v_cache  [128, kv_cap, 2] BF16 (HBM)
//     out0 s_q_grp  [128, 8, 8, 2] BF16 (SRAM)
//     out1 s_k_gath [128, Ck, 2] BF16 (SRAM)
//     out2 s_v_gath [128, Ck, 2] BF16 (SRAM)
//   SRFs (3): pos_L, kv_mask, win_size
//   Grid: dim 1 = t in [0 .. Ck) across 24 TPCs.
// =============================================================================
#if (DF2_OP == 9)

void main(tensor in0, tensor in1, tensor in2, tensor out0, tensor out1, tensor out2,
          int pos_L, int kv_mask, int win_size, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int ctx_only = flags & 1;
    const int Ck = get_dim_size(out1, 1);
    int k_base = pos_L + 1 - win_size;
    if (k_base < 0) k_base = 0;
    const int k_max = ctx_only ? (pos_L - 1) : (pos_L + 7);
    const int k_draft_end = pos_L + 7;
    const bfloat128 z_bf = (bfloat128)0;

    // 1. Load-balanced Q transpose [128, 16, 8] -> [128, 8, 8, 2] (skipped in ctx_only mode!)
    if (!ctx_only) {
        const int q_lo = (start[1] * 16 + Ck - 1) / Ck;
        int q_hi = (end[1] * 16 + Ck - 1) / Ck;
        if (q_hi > 16) q_hi = 16;
#pragma nounroll
        for (int item = q_lo; item < q_hi; ++item) {
            const int r = item & 7;
            const int kvg = item >> 3;
            const int h_base = kvg << 3;
#pragma nounroll
            for (int h = 0; h < 8; ++h) {
                const bfloat128 qv = v_bf16_ld_tnsr_b((int5){0, h_base + h, r, 0, 0}, in0);
                v_bf16_st_tnsr((int5){0, h, r, kvg, 0}, out0, qv);
            }
        }
    }

    // 2. Gather K/V from ring buffer into contiguous SRAM [128, Ck, 2] (4-token batched VRF loads!)
    int t = start[1];
#pragma nounroll
    for (; t + 4 <= end[1]; t += 4) {
        const int kp0 = k_base + t;
        if (kp0 + 3 <= k_max) {
            const int s0 = (kp0 + 0) & kv_mask;
            const int s1 = (kp0 + 1) & kv_mask;
            const int s2 = (kp0 + 2) & kv_mask;
            const int s3 = (kp0 + 3) & kv_mask;
            const bfloat128 k00 = v_bf16_ld_tnsr_b((int5){0, s0, 0, 0, 0}, in1);
            const bfloat128 k01 = v_bf16_ld_tnsr_b((int5){0, s1, 0, 0, 0}, in1);
            const bfloat128 k02 = v_bf16_ld_tnsr_b((int5){0, s2, 0, 0, 0}, in1);
            const bfloat128 k03 = v_bf16_ld_tnsr_b((int5){0, s3, 0, 0, 0}, in1);
            const bfloat128 k10 = v_bf16_ld_tnsr_b((int5){0, s0, 1, 0, 0}, in1);
            const bfloat128 k11 = v_bf16_ld_tnsr_b((int5){0, s1, 1, 0, 0}, in1);
            const bfloat128 k12 = v_bf16_ld_tnsr_b((int5){0, s2, 1, 0, 0}, in1);
            const bfloat128 k13 = v_bf16_ld_tnsr_b((int5){0, s3, 1, 0, 0}, in1);
            const bfloat128 v00 = v_bf16_ld_tnsr_b((int5){0, s0, 0, 0, 0}, in2);
            const bfloat128 v01 = v_bf16_ld_tnsr_b((int5){0, s1, 0, 0, 0}, in2);
            const bfloat128 v02 = v_bf16_ld_tnsr_b((int5){0, s2, 0, 0, 0}, in2);
            const bfloat128 v03 = v_bf16_ld_tnsr_b((int5){0, s3, 0, 0, 0}, in2);
            const bfloat128 v10 = v_bf16_ld_tnsr_b((int5){0, s0, 1, 0, 0}, in2);
            const bfloat128 v11 = v_bf16_ld_tnsr_b((int5){0, s1, 1, 0, 0}, in2);
            const bfloat128 v12 = v_bf16_ld_tnsr_b((int5){0, s2, 1, 0, 0}, in2);
            const bfloat128 v13 = v_bf16_ld_tnsr_b((int5){0, s3, 1, 0, 0}, in2);
            v_bf16_st_tnsr((int5){0, t + 0, 0, 0, 0}, out1, k00);
            v_bf16_st_tnsr((int5){0, t + 1, 0, 0, 0}, out1, k01);
            v_bf16_st_tnsr((int5){0, t + 2, 0, 0, 0}, out1, k02);
            v_bf16_st_tnsr((int5){0, t + 3, 0, 0, 0}, out1, k03);
            v_bf16_st_tnsr((int5){0, t + 0, 1, 0, 0}, out1, k10);
            v_bf16_st_tnsr((int5){0, t + 1, 1, 0, 0}, out1, k11);
            v_bf16_st_tnsr((int5){0, t + 2, 1, 0, 0}, out1, k12);
            v_bf16_st_tnsr((int5){0, t + 3, 1, 0, 0}, out1, k13);
            v_bf16_st_tnsr((int5){0, t + 0, 0, 0, 0}, out2, v00);
            v_bf16_st_tnsr((int5){0, t + 1, 0, 0, 0}, out2, v01);
            v_bf16_st_tnsr((int5){0, t + 2, 0, 0, 0}, out2, v02);
            v_bf16_st_tnsr((int5){0, t + 3, 0, 0, 0}, out2, v03);
            v_bf16_st_tnsr((int5){0, t + 0, 1, 0, 0}, out2, v10);
            v_bf16_st_tnsr((int5){0, t + 1, 1, 0, 0}, out2, v11);
            v_bf16_st_tnsr((int5){0, t + 2, 1, 0, 0}, out2, v12);
            v_bf16_st_tnsr((int5){0, t + 3, 1, 0, 0}, out2, v13);
        } else if (kp0 > k_draft_end) {
            v_bf16_st_tnsr((int5){0, t + 0, 0, 0, 0}, out1, z_bf);
            v_bf16_st_tnsr((int5){0, t + 1, 0, 0, 0}, out1, z_bf);
            v_bf16_st_tnsr((int5){0, t + 2, 0, 0, 0}, out1, z_bf);
            v_bf16_st_tnsr((int5){0, t + 3, 0, 0, 0}, out1, z_bf);
            v_bf16_st_tnsr((int5){0, t + 0, 1, 0, 0}, out1, z_bf);
            v_bf16_st_tnsr((int5){0, t + 1, 1, 0, 0}, out1, z_bf);
            v_bf16_st_tnsr((int5){0, t + 2, 1, 0, 0}, out1, z_bf);
            v_bf16_st_tnsr((int5){0, t + 3, 1, 0, 0}, out1, z_bf);
            v_bf16_st_tnsr((int5){0, t + 0, 0, 0, 0}, out2, z_bf);
            v_bf16_st_tnsr((int5){0, t + 1, 0, 0, 0}, out2, z_bf);
            v_bf16_st_tnsr((int5){0, t + 2, 0, 0, 0}, out2, z_bf);
            v_bf16_st_tnsr((int5){0, t + 3, 0, 0, 0}, out2, z_bf);
            v_bf16_st_tnsr((int5){0, t + 0, 1, 0, 0}, out2, z_bf);
            v_bf16_st_tnsr((int5){0, t + 1, 1, 0, 0}, out2, z_bf);
            v_bf16_st_tnsr((int5){0, t + 2, 1, 0, 0}, out2, z_bf);
            v_bf16_st_tnsr((int5){0, t + 3, 1, 0, 0}, out2, z_bf);
        } else {
#pragma nounroll
            for (int j = 0; j < 4; ++j) {
                const int tj = t + j;
                const int kp = k_base + tj;
                if (kp <= k_max) {
                    const int s = kp & kv_mask;
                    v_bf16_st_tnsr((int5){0, tj, 0, 0, 0}, out1, v_bf16_ld_tnsr_b((int5){0, s, 0, 0, 0}, in1));
                    v_bf16_st_tnsr((int5){0, tj, 1, 0, 0}, out1, v_bf16_ld_tnsr_b((int5){0, s, 1, 0, 0}, in1));
                    v_bf16_st_tnsr((int5){0, tj, 0, 0, 0}, out2, v_bf16_ld_tnsr_b((int5){0, s, 0, 0, 0}, in2));
                    v_bf16_st_tnsr((int5){0, tj, 1, 0, 0}, out2, v_bf16_ld_tnsr_b((int5){0, s, 1, 0, 0}, in2));
                } else if (kp > k_draft_end) {
                    v_bf16_st_tnsr((int5){0, tj, 0, 0, 0}, out1, z_bf);
                    v_bf16_st_tnsr((int5){0, tj, 1, 0, 0}, out1, z_bf);
                    v_bf16_st_tnsr((int5){0, tj, 0, 0, 0}, out2, z_bf);
                    v_bf16_st_tnsr((int5){0, tj, 1, 0, 0}, out2, z_bf);
                }
            }
        }
    }
#pragma nounroll
    for (; t < end[1]; ++t) {
        const int kp = k_base + t;
        if (kp <= k_max) {
            const int s = kp & kv_mask;
            v_bf16_st_tnsr((int5){0, t, 0, 0, 0}, out1, v_bf16_ld_tnsr_b((int5){0, s, 0, 0, 0}, in1));
            v_bf16_st_tnsr((int5){0, t, 1, 0, 0}, out1, v_bf16_ld_tnsr_b((int5){0, s, 1, 0, 0}, in1));
            v_bf16_st_tnsr((int5){0, t, 0, 0, 0}, out2, v_bf16_ld_tnsr_b((int5){0, s, 0, 0, 0}, in2));
            v_bf16_st_tnsr((int5){0, t, 1, 0, 0}, out2, v_bf16_ld_tnsr_b((int5){0, s, 1, 0, 0}, in2));
        } else if (kp > k_draft_end) {
            v_bf16_st_tnsr((int5){0, t, 0, 0, 0}, out1, z_bf);
            v_bf16_st_tnsr((int5){0, t, 1, 0, 0}, out1, z_bf);
            v_bf16_st_tnsr((int5){0, t, 0, 0, 0}, out2, z_bf);
            v_bf16_st_tnsr((int5){0, t, 1, 0, 0}, out2, z_bf);
        }
    }
}

#endif  // DF2_OP == 9

// =============================================================================
// DF2_OP == 10: df2_mme_softmax_d128.o
//   24-TPC balanced 2-row-per-item (grid=64 -> max 6 rows/TPC instead of 8!) exact causal +
//   sliding-window softmax on MME QK tile s_s [Ck, 64, 2] F32 (Ck in {512, 1024, 2176})
//   -> s_p [Ck, 64, 2] BF16, s_m/s_l [1, 64, 2] F32.
//   Tensors (4): in0=s_s, out0=s_p, out1=s_m, out2=s_l.
//   SRFs (3): float scale, int pos_L, int win_size.
//   Grid: dim 1 = g in [0 .. 64) across 24 TPCs.
// =============================================================================
#if (DF2_OP == 10)

__local__ float64 df2_sm_s[2][34]; // 17 KiB VLM (supports up to Ck=2176! <= 80 KiB Large-VLM, small_vlm = 0!)

#define DF2M_EXP2_4(X0,X1,X2,X3, O0,O1,O2,O3) do {                                                          \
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

#define DF2M_RMAX2(V0, V1, O0, O1) do {                                                                 \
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

#define DF2M_RSUM2(V0, V1, O0, O1) do {                                                                 \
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

void main(tensor in0, tensor out0, tensor out1, tensor out2,
          float scale, int pos_L, int win_size) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int Ck = get_dim_size(in0, 0);
    const int n_v64 = Ck >> 6; // 8, 16, or 34
    int k_base = pos_L + 1 - win_size;
    if (k_base < 0) k_base = 0;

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

#pragma nounroll
    for (int g = start[1]; g < end[1]; ++g) {
        const int kvg   = g >> 5;
        const int rg    = g & 31;
        const int r0    = rg << 1;
        const int q_idx = rg >> 2; // both rows share the exact same query r in [0..7]!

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
            float64 a0 = v_f32_ld_tnsr_b((int5){col0,      r0 + 0, kvg, 0, 0}, in0) * kl;
            float64 b0 = v_f32_ld_tnsr_b((int5){col0 + 64, r0 + 0, kvg, 0, 0}, in0) * kl;
            float64 a1 = v_f32_ld_tnsr_b((int5){col0,      r0 + 1, kvg, 0, 0}, in0) * kl;
            float64 b1 = v_f32_ld_tnsr_b((int5){col0 + 64, r0 + 1, kvg, 0, 0}, in0) * kl;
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
            df2_sm_s[0][v] = a0; df2_sm_s[0][v + 1] = b0;
            df2_sm_s[1][v] = a1; df2_sm_s[1][v + 1] = b1;
            mx0 = v_f32_max_b(mx0, v_f32_max_b(a0, b0));
            mx1 = v_f32_max_b(mx1, v_f32_max_b(a1, b1));
        }

        float64 m0, m1;
        DF2M_RMAX2(mx0, mx1, m0, m1);
        const float64 nb0 = (float64)127.0f - m0, nb1 = (float64)127.0f - m1;
        v_f32_st_tnsr_partial((int5){0, r0 + 0, kvg, 0, 0}, out1, m0, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r0 + 1, kvg, 0, 0}, out1, m1, 0, 0);

        float64 sm0 = z0, sm1 = z0;
#pragma nounroll
        for (int v = 0; v < max_v64_ev; v += 2) {
            const int col0 = v << 6;
            float64 a0, b0, a1, b1;
            DF2M_EXP2_4(df2_sm_s[0][v] + nb0, df2_sm_s[0][v + 1] + nb0,
                        df2_sm_s[1][v] + nb1, df2_sm_s[1][v + 1] + nb1,
                        a0, b0, a1, b1);
            sm0 += a0 + b0;
            sm1 += a1 + b1;
            v_bf16_st_tnsr((int5){col0, r0 + 0, kvg, 0, 0}, out0, df2_f32_pair_to_bf16_hw(a0, b0));
            v_bf16_st_tnsr((int5){col0, r0 + 1, kvg, 0, 0}, out0, df2_f32_pair_to_bf16_hw(a1, b1));
        }
#pragma nounroll
        for (int v = max_v64_ev; v < n_v64; v += 2) {
            const int col0 = v << 6;
            v_bf16_st_tnsr((int5){col0, r0 + 0, kvg, 0, 0}, out0, z_bf);
            v_bf16_st_tnsr((int5){col0, r0 + 1, kvg, 0, 0}, out0, z_bf);
        }

        float64 l0, l1;
        DF2M_RSUM2(sm0, sm1, l0, l1);
        v_f32_st_tnsr_partial((int5){0, r0 + 0, kvg, 0, 0}, out2, l0, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r0 + 1, kvg, 0, 0}, out2, l1, 0, 0);
    }
}

#endif  // DF2_OP == 10

// =============================================================================
// DF2_OP == 11: df2_mme_finalize_d128.o
//   16-TPC exact finalize of MME PV [128, 64, 2] F32 -> attn_out [2048, 8] BF16.
//   When pos_L >= 2041 (1..7 exact causal tail tokens beyond Ck=2048), fuses exact FP32 tail
//   online softmax directly with (s_m, s_l, s_pv) so output is 100% bit-exact for ALL pos_L!
//   Tensors (7):
//     in0=s_pv [128,64,2] F32, in1=s_m [1,64,2] F32, in2=s_l [1,64,2] F32,
//     in3=q_rot [128,16,8] BF16, in4=k_cache [128,kv_cap,2] BF16, in5=v_cache [128,kv_cap,2] BF16,
//     out0=attn_out [2048, 8] BF16.
//   SRFs (5): float scale, int pos_L, int kv_mask, int win_size, int Ck.
//   Grid: dim 1 = item in [0 .. 16) across 16 TPCs.
// =============================================================================
#if (DF2_OP == 11)

__local__ bfloat128 df2_tk[8];
__local__ bfloat128 df2_tv[8];

static inline float64 df2_fin_exp2(float64 x) {
    const float64 t = v_f32_max_b(x + 127.0f, 0.0f);
    const int64 n = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = f * 0.0096181291f + 0.0555041087f;
    p = p * f + 0.2402265070f;
    p = p * f + 0.6931471806f;
    p = p * f + 1.0f;
    return p * as_float64(n << 23);
}

void main(tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5, tensor out0,
          float scale, int pos_L, int kv_mask, int win_size, int Ck) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    int k_base = pos_L + 1 - win_size;
    if (k_base < 0) k_base = 0;
    const int tail_beg = k_base + Ck;
    const float kl = scale * 1.44269504088896341f;

    const uint64 lid = read_lane_id_4b_b();
    const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
    const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
    const int64 pick_hi = (int64)((lid >> 2) & 1u);

#pragma nounroll
    for (int item = start[1]; item < end[1]; ++item) {
        const int r = item & 7;
        const int kvg = item >> 3;
        const int h_base = kvg << 3;
        const int row_base = r << 3;
        const int tail_end = pos_L + r + 1;

        if (tail_beg >= tail_end) {
            // Fast path: 0 tail tokens -> pure 2-head-interleaved divide + linear BF16 pack!
#pragma nounroll
            for (int h = 0; h < 8; h += 2) {
                const int r0 = row_base + h;
                const int r1 = r0 + 1;
                const float64 l0 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0, kvg, 0, 0}, in2));
                const float64 l1 = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, kvg, 0, 0}, in2));
                const float64 il0 = dm_rcp(v_f32_max_b(l0, 1.0e-30f));
                const float64 il1 = dm_rcp(v_f32_max_b(l1, 1.0e-30f));
                const float64 a0 = v_f32_ld_tnsr_b((int5){0,  r0, kvg, 0, 0}, in0) * il0;
                const float64 a1 = v_f32_ld_tnsr_b((int5){64, r0, kvg, 0, 0}, in0) * il0;
                const float64 b0 = v_f32_ld_tnsr_b((int5){0,  r1, kvg, 0, 0}, in0) * il1;
                const float64 b1 = v_f32_ld_tnsr_b((int5){64, r1, kvg, 0, 0}, in0) * il1;
                v_bf16_st_tnsr((int5){(h_base + h + 0) << 7, r, 0, 0, 0}, out0, df2_f32_pair_to_bf16_hw(a0, a1));
                v_bf16_st_tnsr((int5){(h_base + h + 1) << 7, r, 0, 0, 0}, out0, df2_f32_pair_to_bf16_hw(b0, b1));
            }
        } else {
            // Exact sliding-window tail merge for 1..7 causal tokens [tail_beg .. tail_end - 1]!
            int tail_len = tail_end - tail_beg;
            if (tail_len > 8) tail_len = 8;
#pragma nounroll
            for (int j = 0; j < tail_len; ++j) {
                const int s = (tail_beg + j) & kv_mask;
                df2_tk[j] = v_bf16_ld_tnsr_b((int5){0, s, kvg, 0, 0}, in4);
                df2_tv[j] = v_bf16_ld_tnsr_b((int5){0, s, kvg, 0, 0}, in5);
            }
#pragma nounroll
            for (int h = 0; h < 8; ++h) {
                const int row = row_base + h;
                const int ha = h_base + h;
                const float64 pv_lo = v_f32_ld_tnsr_b((int5){0,  row, kvg, 0, 0}, in0);
                const float64 pv_hi = v_f32_ld_tnsr_b((int5){64, row, kvg, 0, 0}, in0);
                float64_pair_t oeo = dm_deinterleave_f32_128(pv_lo, pv_hi, shuf_eo, pick_hi);
                float64 oe = oeo.v1, oo = oeo.v2;
                float64 m_cur = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, row, kvg, 0, 0}, in1));
                float64 l_cur = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, row, kvg, 0, 0}, in2));

                const bfloat128 qv = v_bf16_ld_tnsr_b((int5){0, ha, r, 0, 0}, in3);
#pragma nounroll
                for (int j = 0; j < tail_len; ++j) {
                    const float128 prod = v_bf16_mul_acc32_b(qv, df2_tk[j], 0);
                    const float64 sc = dm_row_sum(prod.v1 + prod.v2) * kl;
                    const float64 m_new = v_f32_max_b(m_cur, sc);
                    const float64 al = df2_fin_exp2(m_cur - m_new);
                    const float64 w  = df2_fin_exp2(sc - m_new);
                    const float64_pair_t vv = v_convert_bf16_to_f32_all_b(df2_tv[j]);
                    oe = v_f32_mac_b(w, vv.v1, oe * al);
                    oo = v_f32_mac_b(w, vv.v2, oo * al);
                    l_cur = v_f32_mac_b(l_cur, al, w);
                    m_cur = m_new;
                }
                const float64 inv_l = dm_rcp(v_f32_max_b(l_cur, 1.0e-30f));
                const bfloat128 ob = v_convert_f32_to_bf16_all_b((float64_pair_t){oe * inv_l, oo * inv_l});
                v_bf16_st_tnsr((int5){ha << 7, r, 0, 0, 0}, out0, ob);
            }
        }
    }
}

#endif  // DF2_OP == 11

// =============================================================================
// DF2_OP == 12: df2_kp_conv_s0.o
//   16-TPC FUSED W_kp (side=0, rows 0..255) GEMV + DFlashGroupedConv(side=0, k=2, g=16, B=8, H=2048)!
//   Replaces serial `mme_kp_r8_ (5.51 us)` + SOB + `df2_grouped_conv (4.24 us)` = `9.75 us` with ONE
//   16-TPC kernel (~4.5 us), cutting 10 MME stages + 10 SOB barriers per draft_block (-52 us)!
//   Tensors (4):
//     in0  h_sram [2048, 8]    BF16 (SRAM)
//     in1  w_kp   [2048, 512]  BF16 (HBM)
//     in2  base   [2048, 2, 2] F32  (HBM, side=0 read)
//     out0 h2_out [2048, 8]    BF16 (SRAM)
//   SRFs (0). Grid: dim 1 = item in [0 .. 16) (each TPC owns 128 contiguous channels = 8 groups!).
// =============================================================================
#if (DF2_OP == 12)

__local__ bfloat128 df2_kp0_h[8][16];  // 32 KiB VLM (all 8 tokens x 2048 BF16)
__local__ bfloat128 df2_kp0_w[16];     //  4 KiB VLM (1 full 4 KiB HBM weight row pre-issued in burst!)
__local__ float64   df2_kp0_dt[4][8];  //  8 KiB VLM ([0]=t0_lo, [1]=t0_hi, [2]=t1_lo, [3]=t1_hi)

#define DF2_KP_RSUM4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                               \
    float64 a0_ = (V0) + v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));    \
    float64 a1_ = (V1) + v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));    \
    float64 a2_ = (V2) + v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));    \
    float64 a3_ = (V3) + v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));    \
    a0_ += v_f32_mov_dual_group_all_b(a0_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a0_);                    \
    a1_ += v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a1_);                    \
    a2_ += v_f32_mov_dual_group_all_b(a2_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a2_);                    \
    a3_ += v_f32_mov_dual_group_all_b(a3_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a3_);                    \
    a0_ += v_f32_mov_group_b(a0_, DM_ALL_MASK, DM_SWAP_GRP, a0_);                                       \
    a1_ += v_f32_mov_group_b(a1_, DM_ALL_MASK, DM_SWAP_GRP, a1_);                                       \
    a2_ += v_f32_mov_group_b(a2_, DM_ALL_MASK, DM_SWAP_GRP, a2_);                                       \
    a3_ += v_f32_mov_group_b(a3_, DM_ALL_MASK, DM_SWAP_GRP, a3_);                                       \
    a0_ += v_f32_shuffle_b(a0_, sh4, 0, a0_);                                                           \
    a1_ += v_f32_shuffle_b(a1_, sh4, 0, a1_);                                                           \
    a2_ += v_f32_shuffle_b(a2_, sh4, 0, a2_);                                                           \
    a3_ += v_f32_shuffle_b(a3_, sh4, 0, a3_);                                                           \
    a0_ += v_f32_shuffle_b(a0_, sh2, 0, a0_);                                                           \
    a1_ += v_f32_shuffle_b(a1_, sh2, 0, a1_);                                                           \
    a2_ += v_f32_shuffle_b(a2_, sh2, 0, a2_);                                                           \
    a3_ += v_f32_shuffle_b(a3_, sh2, 0, a3_);                                                           \
    (O0) = a0_ + v_f32_shuffle_b(a0_, sh1, 0, a0_);                                                     \
    (O1) = a1_ + v_f32_shuffle_b(a1_, sh1, 0, a1_);                                                     \
    (O2) = a2_ + v_f32_shuffle_b(a2_, sh1, 0, a2_);                                                     \
    (O3) = a3_ + v_f32_shuffle_b(a3_, sh1, 0, a3_);                                                     \
} while (0)

#define DF2_KP0_DOT8_ROW(ROW_N, D0, D1, D2, D3, D4, D5, D6, D7) do {                                    \
    const int rn_ = (ROW_N);                                                                            \
    const bfloat128 w0_  = v_bf16_ld_tnsr_b((int5){ 0 << 7, rn_, 0, 0, 0}, in1);                        \
    const bfloat128 w1_  = v_bf16_ld_tnsr_b((int5){ 1 << 7, rn_, 0, 0, 0}, in1);                        \
    const bfloat128 w2_  = v_bf16_ld_tnsr_b((int5){ 2 << 7, rn_, 0, 0, 0}, in1);                        \
    const bfloat128 w3_  = v_bf16_ld_tnsr_b((int5){ 3 << 7, rn_, 0, 0, 0}, in1);                        \
    const bfloat128 w4_  = v_bf16_ld_tnsr_b((int5){ 4 << 7, rn_, 0, 0, 0}, in1);                        \
    const bfloat128 w5_  = v_bf16_ld_tnsr_b((int5){ 5 << 7, rn_, 0, 0, 0}, in1);                        \
    const bfloat128 w6_  = v_bf16_ld_tnsr_b((int5){ 6 << 7, rn_, 0, 0, 0}, in1);                        \
    const bfloat128 w7_  = v_bf16_ld_tnsr_b((int5){ 7 << 7, rn_, 0, 0, 0}, in1);                        \
    const bfloat128 w8_  = v_bf16_ld_tnsr_b((int5){ 8 << 7, rn_, 0, 0, 0}, in1);                        \
    const bfloat128 w9_  = v_bf16_ld_tnsr_b((int5){ 9 << 7, rn_, 0, 0, 0}, in1);                        \
    const bfloat128 w10_ = v_bf16_ld_tnsr_b((int5){10 << 7, rn_, 0, 0, 0}, in1);                        \
    const bfloat128 w11_ = v_bf16_ld_tnsr_b((int5){11 << 7, rn_, 0, 0, 0}, in1);                        \
    const bfloat128 w12_ = v_bf16_ld_tnsr_b((int5){12 << 7, rn_, 0, 0, 0}, in1);                        \
    const bfloat128 w13_ = v_bf16_ld_tnsr_b((int5){13 << 7, rn_, 0, 0, 0}, in1);                        \
    const bfloat128 w14_ = v_bf16_ld_tnsr_b((int5){14 << 7, rn_, 0, 0, 0}, in1);                        \
    const bfloat128 w15_ = v_bf16_ld_tnsr_b((int5){15 << 7, rn_, 0, 0, 0}, in1);                        \
    df2_kp0_w[0]=w0_;  df2_kp0_w[1]=w1_;  df2_kp0_w[2]=w2_;  df2_kp0_w[3]=w3_;                          \
    df2_kp0_w[4]=w4_;  df2_kp0_w[5]=w5_;  df2_kp0_w[6]=w6_;  df2_kp0_w[7]=w7_;                          \
    df2_kp0_w[8]=w8_;  df2_kp0_w[9]=w9_;  df2_kp0_w[10]=w10_;df2_kp0_w[11]=w11_;                        \
    df2_kp0_w[12]=w12_;df2_kp0_w[13]=w13_;df2_kp0_w[14]=w14_;df2_kp0_w[15]=w15_;                        \
    float128 p0_ = {(float64)0.0f, (float64)0.0f}, p1_ = {(float64)0.0f, (float64)0.0f};                \
    float128 p2_ = {(float64)0.0f, (float64)0.0f}, p3_ = {(float64)0.0f, (float64)0.0f};                \
    float128 p4_ = {(float64)0.0f, (float64)0.0f}, p5_ = {(float64)0.0f, (float64)0.0f};                \
    float128 p6_ = {(float64)0.0f, (float64)0.0f}, p7_ = {(float64)0.0f, (float64)0.0f};                \
    _Pragma("nounroll")                                                                                 \
    for (int t_ = 0; t_ < 16; t_ += 2) {                                                                \
        const bfloat128 wa_ = df2_kp0_w[t_];                                                            \
        const bfloat128 wb_ = df2_kp0_w[t_ + 1];                                                        \
        p0_ = v_bf16_mac_acc32_b(df2_kp0_h[0][t_], wa_, p0_, 0);                                        \
        p1_ = v_bf16_mac_acc32_b(df2_kp0_h[1][t_], wa_, p1_, 0);                                        \
        p2_ = v_bf16_mac_acc32_b(df2_kp0_h[2][t_], wa_, p2_, 0);                                        \
        p3_ = v_bf16_mac_acc32_b(df2_kp0_h[3][t_], wa_, p3_, 0);                                        \
        p4_ = v_bf16_mac_acc32_b(df2_kp0_h[4][t_], wa_, p4_, 0);                                        \
        p5_ = v_bf16_mac_acc32_b(df2_kp0_h[5][t_], wa_, p5_, 0);                                        \
        p6_ = v_bf16_mac_acc32_b(df2_kp0_h[6][t_], wa_, p6_, 0);                                        \
        p7_ = v_bf16_mac_acc32_b(df2_kp0_h[7][t_], wa_, p7_, 0);                                        \
        p0_ = v_bf16_mac_acc32_b(df2_kp0_h[0][t_ + 1], wb_, p0_, 0);                                    \
        p1_ = v_bf16_mac_acc32_b(df2_kp0_h[1][t_ + 1], wb_, p1_, 0);                                    \
        p2_ = v_bf16_mac_acc32_b(df2_kp0_h[2][t_ + 1], wb_, p2_, 0);                                    \
        p3_ = v_bf16_mac_acc32_b(df2_kp0_h[3][t_ + 1], wb_, p3_, 0);                                    \
        p4_ = v_bf16_mac_acc32_b(df2_kp0_h[4][t_ + 1], wb_, p4_, 0);                                    \
        p5_ = v_bf16_mac_acc32_b(df2_kp0_h[5][t_ + 1], wb_, p5_, 0);                                    \
        p6_ = v_bf16_mac_acc32_b(df2_kp0_h[6][t_ + 1], wb_, p6_, 0);                                    \
        p7_ = v_bf16_mac_acc32_b(df2_kp0_h[7][t_ + 1], wb_, p7_, 0);                                    \
    }                                                                                                   \
    DF2_KP_RSUM4(p0_.v1 + p0_.v2, p1_.v1 + p1_.v2, p2_.v1 + p2_.v2, p3_.v1 + p3_.v2, (D0), (D1), (D2), (D3)); \
    DF2_KP_RSUM4(p4_.v1 + p4_.v2, p5_.v1 + p5_.v2, p6_.v1 + p6_.v2, p7_.v1 + p7_.v2, (D4), (D5), (D6), (D7)); \
    (D0) = dm_bf16_round64(D0); (D1) = dm_bf16_round64(D1);                                             \
    (D2) = dm_bf16_round64(D2); (D3) = dm_bf16_round64(D3);                                             \
    (D4) = dm_bf16_round64(D4); (D5) = dm_bf16_round64(D5);                                             \
    (D6) = dm_bf16_round64(D6); (D7) = dm_bf16_round64(D7);                                             \
} while (0)

void main(tensor in0, tensor in1, tensor in2, tensor out0) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const uint64 raw_lid = read_lane_id_4b_b();
    const int64  dg_id   = as_int64((raw_lid >> 4) & 3u);
    const uint64 lanes8  = raw_lid & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4 = *((const uchar256*)&c4_u);
    const uchar256 sh2 = *((const uchar256*)&c2_u);
    const uchar256 sh1 = *((const uchar256*)&c1_u);

    // Preload all 8 tokens of h_sram [2048, 8] into VLM once (32 KiB)
#pragma nounroll
    for (int j = 0; j < 8; ++j) {
#pragma nounroll
        for (int t = 0; t < 16; t += 2) {
            df2_kp0_h[j][t]     = v_bf16_ld_tnsr_b((int5){t << 7,       j, 0, 0, 0}, in0);
            df2_kp0_h[j][t + 1] = v_bf16_ld_tnsr_b((int5){(t + 1) << 7, j, 0, 0, 0}, in0);
        }
    }

#pragma nounroll
    for (int item = start[1]; item < end[1]; ++item) {
        const int g_base = item << 3;   // 8 groups -> 128 channels!
        const int c_base = item << 7;

#pragma nounroll
        for (int slot = 0; slot < 4; ++slot) {
            const int base_row = ((slot & 2) << 6) + g_base + ((slot & 1) << 2);
            float64 dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f, dt3 = 0.0f;
            float64 dt4 = 0.0f, dt5 = 0.0f, dt6 = 0.0f, dt7 = 0.0f;
#pragma nounroll
            for (int u = 0; u < 4; ++u) {
                float64 r0, r1, r2, r3, r4, r5, r6, r7;
                DF2_KP0_DOT8_ROW(base_row + u, r0, r1, r2, r3, r4, r5, r6, r7);
                const bool64 is_dg = v_i32_cmp_eq_b(dg_id, u);
                dt0 = v_f32_mov_vb(r0, 0, dt0, is_dg, 0);
                dt1 = v_f32_mov_vb(r1, 0, dt1, is_dg, 0);
                dt2 = v_f32_mov_vb(r2, 0, dt2, is_dg, 0);
                dt3 = v_f32_mov_vb(r3, 0, dt3, is_dg, 0);
                dt4 = v_f32_mov_vb(r4, 0, dt4, is_dg, 0);
                dt5 = v_f32_mov_vb(r5, 0, dt5, is_dg, 0);
                dt6 = v_f32_mov_vb(r6, 0, dt6, is_dg, 0);
                dt7 = v_f32_mov_vb(r7, 0, dt7, is_dg, 0);
            }
            df2_kp0_dt[slot][0] = dt0; df2_kp0_dt[slot][1] = dt1;
            df2_kp0_dt[slot][2] = dt2; df2_kp0_dt[slot][3] = dt3;
            df2_kp0_dt[slot][4] = dt4; df2_kp0_dt[slot][5] = dt5;
            df2_kp0_dt[slot][6] = dt6; df2_kp0_dt[slot][7] = dt7;
        }

        const float64 b0_lo = v_f32_ld_tnsr_b((int5){c_base +  0, 0, 0, 0, 0}, in2);
        const float64 b0_hi = v_f32_ld_tnsr_b((int5){c_base + 64, 0, 0, 0, 0}, in2);
        const float64 b1_lo = v_f32_ld_tnsr_b((int5){c_base +  0, 1, 0, 0, 0}, in2);
        const float64 b1_hi = v_f32_ld_tnsr_b((int5){c_base + 64, 1, 0, 0, 0}, in2);

#pragma nounroll
        for (int j = 0; j < 8; ++j) {
            const float128 zc = convert_bfloat128_to_float128(df2_kp0_h[j][item], SW_LINEAR);
            float64 o0 = (b0_lo + df2_kp0_dt[0][j]) * zc.v1;
            float64 o1 = (b0_hi + df2_kp0_dt[1][j]) * zc.v2;
            if (j >= 1) {
                const float128 zp = convert_bfloat128_to_float128(df2_kp0_h[j - 1][item], SW_LINEAR);
                o0 = v_f32_mac_b(b1_lo + df2_kp0_dt[2][j], zp.v1, o0);
                o1 = v_f32_mac_b(b1_hi + df2_kp0_dt[3][j], zp.v2, o1);
            }
            v_bf16_st_tnsr((int5){c_base, j, 0, 0, 0}, out0, df2_f32_pair_to_bf16_hw(o0, o1));
        }
    }
}

#endif  // DF2_OP == 12

// =============================================================================
// DF2_OP == 13: df2_kp_s1.o
//   16-TPC W_kp side-1 (rows 256..511) GEMV -> delta_sram[256..511, 0..7] BF16!
//   Runs 100% IN PARALLEL with `o_proj` (6.75 us) or `gate_up` (24.93 us) -> 0.0 us critical path!
//   Reads only 1.0 MiB total of W_kp across all 16 TPCs (minimal HBM contention with MME).
//   Tensors (3):
//     in0  h_sram     [2048, 8]   BF16 (SRAM)
//     in1  w_kp       [2048, 512] BF16 (HBM)
//     out0 delta_sram [512, 8]    BF16 (SRAM, writes cols 256..511 via 32B-aligned partial stores)
//   SRFs (0). Grid: dim 1 = item in [0 .. 16) (each TPC owns 16 rows: 256 + item*16 .. +15).
// =============================================================================
#if (DF2_OP == 13)

__local__ bfloat128 df2_kp1_h[8][16];  // 32 KiB VLM
__local__ bfloat128 df2_kp1_w[16];     //  4 KiB VLM (1 full 4 KiB HBM weight row pre-issued in burst!)

#define DF2_KP1_RSUM4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                              \
    float64 a0_ = (V0) + v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));    \
    float64 a1_ = (V1) + v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));    \
    float64 a2_ = (V2) + v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));    \
    float64 a3_ = (V3) + v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));    \
    a0_ += v_f32_mov_dual_group_all_b(a0_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a0_);                    \
    a1_ += v_f32_mov_dual_group_all_b(a1_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a1_);                    \
    a2_ += v_f32_mov_dual_group_all_b(a2_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a2_);                    \
    a3_ += v_f32_mov_dual_group_all_b(a3_, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a3_);                    \
    a0_ += v_f32_mov_group_b(a0_, DM_ALL_MASK, DM_SWAP_GRP, a0_);                                       \
    a1_ += v_f32_mov_group_b(a1_, DM_ALL_MASK, DM_SWAP_GRP, a1_);                                       \
    a2_ += v_f32_mov_group_b(a2_, DM_ALL_MASK, DM_SWAP_GRP, a2_);                                       \
    a3_ += v_f32_mov_group_b(a3_, DM_ALL_MASK, DM_SWAP_GRP, a3_);                                       \
    a0_ += v_f32_shuffle_b(a0_, sh4, 0, a0_);                                                           \
    a1_ += v_f32_shuffle_b(a1_, sh4, 0, a1_);                                                           \
    a2_ += v_f32_shuffle_b(a2_, sh4, 0, a2_);                                                           \
    a3_ += v_f32_shuffle_b(a3_, sh4, 0, a3_);                                                           \
    a0_ += v_f32_shuffle_b(a0_, sh2, 0, a0_);                                                           \
    a1_ += v_f32_shuffle_b(a1_, sh2, 0, a1_);                                                           \
    a2_ += v_f32_shuffle_b(a2_, sh2, 0, a2_);                                                           \
    a3_ += v_f32_shuffle_b(a3_, sh2, 0, a3_);                                                           \
    (O0) = a0_ + v_f32_shuffle_b(a0_, sh1, 0, a0_);                                                     \
    (O1) = a1_ + v_f32_shuffle_b(a1_, sh1, 0, a1_);                                                     \
    (O2) = a2_ + v_f32_shuffle_b(a2_, sh1, 0, a2_);                                                     \
    (O3) = a3_ + v_f32_shuffle_b(a3_, sh1, 0, a3_);                                                     \
} while (0)

void main(tensor in0, tensor in1, tensor out0) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const uint64 raw_lid = read_lane_id_4b_b();
    const int64 lane64   = as_int64(raw_lid);
    const uint64 lanes8  = raw_lid & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4 = *((const uchar256*)&c4_u);
    const uchar256 sh2 = *((const uchar256*)&c2_u);
    const uchar256 sh1 = *((const uchar256*)&c1_u);

    // Preload all 8 tokens of h_sram [2048, 8] into VLM once (32 KiB)
#pragma nounroll
    for (int j = 0; j < 8; ++j) {
#pragma nounroll
        for (int t = 0; t < 16; t += 2) {
            df2_kp1_h[j][t]     = v_bf16_ld_tnsr_b((int5){t << 7,       j, 0, 0, 0}, in0);
            df2_kp1_h[j][t + 1] = v_bf16_ld_tnsr_b((int5){(t + 1) << 7, j, 0, 0, 0}, in0);
        }
    }

    const float64 z0 = 0.0f;
#pragma nounroll
    for (int item = start[1]; item < end[1]; ++item) {
        const int n_base = 256 + (item << 4);
        float64 o0 = z0, o1 = z0, o2 = z0, o3 = z0;
        float64 o4 = z0, o5 = z0, o6 = z0, o7 = z0;

#pragma nounroll
        for (int u = 0; u < 16; ++u) {
            const int rn = n_base + u;
            const bfloat128 w0  = v_bf16_ld_tnsr_b((int5){ 0 << 7, rn, 0, 0, 0}, in1);
            const bfloat128 w1  = v_bf16_ld_tnsr_b((int5){ 1 << 7, rn, 0, 0, 0}, in1);
            const bfloat128 w2  = v_bf16_ld_tnsr_b((int5){ 2 << 7, rn, 0, 0, 0}, in1);
            const bfloat128 w3  = v_bf16_ld_tnsr_b((int5){ 3 << 7, rn, 0, 0, 0}, in1);
            const bfloat128 w4  = v_bf16_ld_tnsr_b((int5){ 4 << 7, rn, 0, 0, 0}, in1);
            const bfloat128 w5  = v_bf16_ld_tnsr_b((int5){ 5 << 7, rn, 0, 0, 0}, in1);
            const bfloat128 w6  = v_bf16_ld_tnsr_b((int5){ 6 << 7, rn, 0, 0, 0}, in1);
            const bfloat128 w7  = v_bf16_ld_tnsr_b((int5){ 7 << 7, rn, 0, 0, 0}, in1);
            const bfloat128 w8  = v_bf16_ld_tnsr_b((int5){ 8 << 7, rn, 0, 0, 0}, in1);
            const bfloat128 w9  = v_bf16_ld_tnsr_b((int5){ 9 << 7, rn, 0, 0, 0}, in1);
            const bfloat128 w10 = v_bf16_ld_tnsr_b((int5){10 << 7, rn, 0, 0, 0}, in1);
            const bfloat128 w11 = v_bf16_ld_tnsr_b((int5){11 << 7, rn, 0, 0, 0}, in1);
            const bfloat128 w12 = v_bf16_ld_tnsr_b((int5){12 << 7, rn, 0, 0, 0}, in1);
            const bfloat128 w13 = v_bf16_ld_tnsr_b((int5){13 << 7, rn, 0, 0, 0}, in1);
            const bfloat128 w14 = v_bf16_ld_tnsr_b((int5){14 << 7, rn, 0, 0, 0}, in1);
            const bfloat128 w15 = v_bf16_ld_tnsr_b((int5){15 << 7, rn, 0, 0, 0}, in1);
            df2_kp1_w[0]=w0;  df2_kp1_w[1]=w1;  df2_kp1_w[2]=w2;  df2_kp1_w[3]=w3;
            df2_kp1_w[4]=w4;  df2_kp1_w[5]=w5;  df2_kp1_w[6]=w6;  df2_kp1_w[7]=w7;
            df2_kp1_w[8]=w8;  df2_kp1_w[9]=w9;  df2_kp1_w[10]=w10;df2_kp1_w[11]=w11;
            df2_kp1_w[12]=w12;df2_kp1_w[13]=w13;df2_kp1_w[14]=w14;df2_kp1_w[15]=w15;
            float128 p0 = {z0, z0}, p1 = {z0, z0}, p2 = {z0, z0}, p3 = {z0, z0};
            float128 p4 = {z0, z0}, p5 = {z0, z0}, p6 = {z0, z0}, p7 = {z0, z0};
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                const bfloat128 wa = df2_kp1_w[t];
                const bfloat128 wb = df2_kp1_w[t + 1];
                p0 = v_bf16_mac_acc32_b(df2_kp1_h[0][t], wa, p0, 0);
                p1 = v_bf16_mac_acc32_b(df2_kp1_h[1][t], wa, p1, 0);
                p2 = v_bf16_mac_acc32_b(df2_kp1_h[2][t], wa, p2, 0);
                p3 = v_bf16_mac_acc32_b(df2_kp1_h[3][t], wa, p3, 0);
                p4 = v_bf16_mac_acc32_b(df2_kp1_h[4][t], wa, p4, 0);
                p5 = v_bf16_mac_acc32_b(df2_kp1_h[5][t], wa, p5, 0);
                p6 = v_bf16_mac_acc32_b(df2_kp1_h[6][t], wa, p6, 0);
                p7 = v_bf16_mac_acc32_b(df2_kp1_h[7][t], wa, p7, 0);
                p0 = v_bf16_mac_acc32_b(df2_kp1_h[0][t + 1], wb, p0, 0);
                p1 = v_bf16_mac_acc32_b(df2_kp1_h[1][t + 1], wb, p1, 0);
                p2 = v_bf16_mac_acc32_b(df2_kp1_h[2][t + 1], wb, p2, 0);
                p3 = v_bf16_mac_acc32_b(df2_kp1_h[3][t + 1], wb, p3, 0);
                p4 = v_bf16_mac_acc32_b(df2_kp1_h[4][t + 1], wb, p4, 0);
                p5 = v_bf16_mac_acc32_b(df2_kp1_h[5][t + 1], wb, p5, 0);
                p6 = v_bf16_mac_acc32_b(df2_kp1_h[6][t + 1], wb, p6, 0);
                p7 = v_bf16_mac_acc32_b(df2_kp1_h[7][t + 1], wb, p7, 0);
            }
            float64 d0, d1, d2, d3, d4, d5, d6, d7;
            DF2_KP1_RSUM4(p0.v1 + p0.v2, p1.v1 + p1.v2, p2.v1 + p2.v2, p3.v1 + p3.v2, d0, d1, d2, d3);
            DF2_KP1_RSUM4(p4.v1 + p4.v2, p5.v1 + p5.v2, p6.v1 + p6.v2, p7.v1 + p7.v2, d4, d5, d6, d7);
            const bool64 is_u = v_i32_cmp_eq_b(lane64, u);
            o0 = v_f32_mov_vb(d0, 0, o0, is_u, 0);
            o1 = v_f32_mov_vb(d1, 0, o1, is_u, 0);
            o2 = v_f32_mov_vb(d2, 0, o2, is_u, 0);
            o3 = v_f32_mov_vb(d3, 0, o3, is_u, 0);
            o4 = v_f32_mov_vb(d4, 0, o4, is_u, 0);
            o5 = v_f32_mov_vb(d5, 0, o5, is_u, 0);
            o6 = v_f32_mov_vb(d6, 0, o6, is_u, 0);
            o7 = v_f32_mov_vb(d7, 0, o7, is_u, 0);
        }

        v_bf16_st_tnsr_partial((int5){n_base, 0, 0, 0, 0}, out0, df2_f32_pair_to_bf16_hw(o0, z0), 15, 0);
        v_bf16_st_tnsr_partial((int5){n_base, 1, 0, 0, 0}, out0, df2_f32_pair_to_bf16_hw(o1, z0), 15, 0);
        v_bf16_st_tnsr_partial((int5){n_base, 2, 0, 0, 0}, out0, df2_f32_pair_to_bf16_hw(o2, z0), 15, 0);
        v_bf16_st_tnsr_partial((int5){n_base, 3, 0, 0, 0}, out0, df2_f32_pair_to_bf16_hw(o3, z0), 15, 0);
        v_bf16_st_tnsr_partial((int5){n_base, 4, 0, 0, 0}, out0, df2_f32_pair_to_bf16_hw(o4, z0), 15, 0);
        v_bf16_st_tnsr_partial((int5){n_base, 5, 0, 0, 0}, out0, df2_f32_pair_to_bf16_hw(o5, z0), 15, 0);
        v_bf16_st_tnsr_partial((int5){n_base, 6, 0, 0, 0}, out0, df2_f32_pair_to_bf16_hw(o6, z0), 15, 0);
        v_bf16_st_tnsr_partial((int5){n_base, 7, 0, 0, 0}, out0, df2_f32_pair_to_bf16_hw(o7, z0), 15, 0);
    }
}

#endif  // DF2_OP == 13

// =============================================================================
// DF2_OP == 14: df2_qknorm_mme16.o
//   16-TPC MME-direct Q/K 1-centered RMSNorm + NeoX-128 RoPE + dual scatter!
//   Writes q_rot directly to MME layout `mme_q_grp [128, 8, 8, 2]` AND writes the 8 draft K/V tokens
//   to BOTH ring cache (`k_cache, v_cache`) AND MME SRAM gather buffers (`s_k_gath, s_v_gath`)!
//   Tensors (11):
//     in0=q_raw [2048,8], in1=kv_raw [512,8], in2=q_norm [128], in3=k_norm [128],
//     in4=cos [64,max_pos], in5=sin [64,max_pos],
//     out0=mme_q_grp [128,8,8,2], out1=k_cache [128,kv_cap,2], out2=v_cache [128,kv_cap,2],
//     out3=s_k_gath [128,Ck,2], out4=s_v_gath [128,Ck,2].
//   SRFs (3): float eps, int pos_start, int kv_mask.
//   Grid: dim 1 = item in [0 .. 16) (r = item & 7, kvg = item >> 3 -> 16 TPCs!).
// =============================================================================
#if (DF2_OP == 14)

void main(tensor in0, tensor in1, tensor in2, tensor in3, tensor in4, tensor in5,
          tensor out0, tensor out1, tensor out2, tensor out3, tensor out4,
          float eps, int pos_start, int kv_mask) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int max_pos = get_dim_size(in4, 1);
    const int Ck      = get_dim_size(out3, 1);
    int k_base = pos_start + 1 - 2048;
    if (k_base < 0) k_base = 0;

    const float64 qw_lo = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in2);
    const float64 qw_hi = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in2);
    const float64 kw_lo = v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in3);
    const float64 kw_hi = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in3);

#pragma nounroll
    for (int item = start[1]; item < end[1]; ++item) {
        const int r   = item & 7;
        const int kvg = item >> 3;
        const int pos = pos_start + r;
        const int p   = ((unsigned int)pos < (unsigned int)max_pos) ? pos : 0;
        const int sl  = pos & kv_mask;

        const float64 cos64 = v_f32_ld_tnsr_b((int5){0, p, 0, 0, 0}, in4);
        const float64 sin64 = v_f32_ld_tnsr_b((int5){0, p, 0, 0, 0}, in5);

        const bfloat128 k_raw = v_bf16_ld_tnsr_b((int5){kvg << 7, r, 0, 0, 0}, in1);
        const bfloat128 v_raw = v_bf16_ld_tnsr_b((int5){256 + (kvg << 7), r, 0, 0, 0}, in1);
        const bfloat128 k_rot = df2_norm_rope_d128(k_raw, kw_lo, kw_hi, cos64, sin64, eps);
        v_bf16_st_tnsr((int5){0, sl, kvg, 0, 0}, out1, k_rot);
        v_bf16_st_tnsr((int5){0, sl, kvg, 0, 0}, out2, v_raw);

        const int gt = pos - k_base;
        if (gt >= 0 && gt < Ck) {
            v_bf16_st_tnsr((int5){0, gt, kvg, 0, 0}, out3, k_rot);
            v_bf16_st_tnsr((int5){0, gt, kvg, 0, 0}, out4, v_raw);
        }

        const int h_base = kvg << 3;
#pragma nounroll
        for (int h = 0; h < 8; ++h) {
            const bfloat128 q_raw = v_bf16_ld_tnsr_b((int5){(h_base + h) << 7, r, 0, 0, 0}, in0);
            const bfloat128 q_rot = df2_norm_rope_d128(q_raw, qw_lo, qw_hi, cos64, sin64, eps);
            v_bf16_st_tnsr((int5){0, h, r, kvg, 0}, out0, q_rot);
        }
    }
}

#endif  // DF2_OP == 14

// =============================================================================
// DF2_OP == 15: df2_ingest_knorm_5l.o
//   24-TPC fused 5-layer K-norm + NeoX-128 RoPE + ring KV scatter for `ingest_context`!
//   Replaces 5 serial `df2_qknorm_neox128_kv(do_q=0)` stages with 1 single 24-TPC call!
//   Tensors (6):
//     in0=ctx_kv_5l [2560, R] BF16, in1=k_norm_5l [128, 5] F32,
//     in2=cos [64, max_pos] F32, in3=sin [64, max_pos] F32,
//     out0=k_cache_5l [128, kv_cap, 2, 5] BF16, out1=v_cache_5l [128, kv_cap, 2, 5] BF16.
//   SRFs (3): float eps, int pos_start, int kv_mask.
//   Grid: dim 1 = item in [0 .. 5 * R) across min(5 * R, 24) TPCs.
// =============================================================================
#if (DF2_OP == 15)

void main(tensor in0, tensor in1, tensor in2, tensor in3, tensor out0, tensor out1,
          float eps, int pos_start, int kv_mask) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int max_pos = get_dim_size(in2, 1);

#pragma nounroll
    for (int item = start[1]; item < end[1]; ++item) {
        const int r = item >> 3;
        const int l = item & 7;
        if (l >= 5) continue;
        const int pos = pos_start + r;
        const int p   = ((unsigned int)pos < (unsigned int)max_pos) ? pos : 0;
        const int sl  = pos & kv_mask;

        const float64 kw_lo = v_f32_ld_tnsr_b((int5){0,  l, 0, 0, 0}, in1);
        const float64 kw_hi = v_f32_ld_tnsr_b((int5){64, l, 0, 0, 0}, in1);
        const float64 cos64 = v_f32_ld_tnsr_b((int5){0, p, 0, 0, 0}, in2);
        const float64 sin64 = v_f32_ld_tnsr_b((int5){0, p, 0, 0, 0}, in3);
        const int col_base  = l << 9;  // l * 512

        const bfloat128 k0 = df2_norm_rope_d128(v_bf16_ld_tnsr_b((int5){col_base,       r, 0, 0, 0}, in0), kw_lo, kw_hi, cos64, sin64, eps);
        const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){col_base + 256, r, 0, 0, 0}, in0);
        const bfloat128 k1 = df2_norm_rope_d128(v_bf16_ld_tnsr_b((int5){col_base + 128, r, 0, 0, 0}, in0), kw_lo, kw_hi, cos64, sin64, eps);
        const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){col_base + 384, r, 0, 0, 0}, in0);
        v_bf16_st_tnsr((int5){0, sl, 0, l, 0}, out0, k0);
        v_bf16_st_tnsr((int5){0, sl, 0, l, 0}, out1, v0);
        v_bf16_st_tnsr((int5){0, sl, 1, l, 0}, out0, k1);
        v_bf16_st_tnsr((int5){0, sl, 1, l, 0}, out1, v1);
    }
}

#endif  // DF2_OP == 15
