// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel: Qwen4-35B-A3B-Dflash2 RMSNorm, Quant, GroupedConv & Embed Gather.
//   LUT-free (uses_hw_lut = 0), small_vlm = 1 (<= 16 KiB VLM), < 32 KiB .text.
//
// Modes (flags & 3):
//   Mode 0: Unshifted RMSNorm (H=2048, * w, NOT +1!) + Optional FP8 Dequant on input (sx * sw_int)
//           + Optional Residual Add + Optional BF16 / Gaudi2-Safe FP8 E4M3-143 Dynamic Per-Row Quant.
//   Mode 1: Arbitrary-Width Streaming Per-Row BF16 -> Gaudi2-Safe FP8 E4M3-143 Quant (D % 256 == 0, e.g. 10240).
//   Mode 2: 2-Tap DFlashGroupedConv (H=2048, num_groups=128, group_size=16, block_size=8, side=0 prepare / side=1 finish)
//           + Optional FP8 Dequant on input + Optional BF16 / Gaudi2-Safe FP8 Quant on output.
//   Mode 3: Token Embedding Row Gather (embed_tokens BF16 [2048, V], block_ids I32 [8] -> h_res BF16 [2048, 8]).
//
// Tensors (10 <= 16 TPC limit, dim 0 fastest):
//   0 in0     Mode 0: x/branch BF16 [2048, R]; Mode 1: x BF16 [D, R]; Mode 2: x BF16 [2048, 8];
//             Mode 3: embed_tokens BF16 [2048, V]
//   1 in1     Mode 0: res_in BF16 [2048, R]; Mode 2: coeffs BF16 [512, 8]; Mode 3: block_ids I32 [8]
//   2 w_aux   Mode 0: norm_w F32 [2048] (UNSHIFTED); Mode 2: conv_base BF16 [2048, 2, 2] ([H, tap=2, side=2])
//   3 dq_sx   Mode 0 & Mode 2 (fold_dq=1): F32 [1, R]
//   4 dq_sw   Mode 0 & Mode 2 (fold_dq=1): F32 [2048] (pre-interleaved s_int)
//   5 out0    Mode 0 (add_res=1): res_out BF16 [2048, R]; Mode 3: h_res BF16 [2048, 8]
//   6 out1    Mode 0 & Mode 2 (write_bf16=1): y_bf16 BF16 [2048, R]
//   7 out2    Mode 0, 1, 2 (do_fp8=1): y_f8 F8 [D, R]
//   8 out3    Mode 0, 1, 2 (do_fp8=1): y_sx F32 [1, R]
//   9 dummy   unused spare slot (valid addr)
//
// Scalar SRFs:
//   S0 float eps     (1e-6f)
//   S1 float inv_d   (1.0f / 2048.0f)
//   S2 int   p0      (Mode 2: side [0=prepare, 1=finish])
//   S3 int   flags   (bits 0..1: mode [0..3];
//                     bit 2: fold_dq; bit 3: add_res; bit 4: write_bf16; bit 5: do_fp8)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef DF_RC_MODE_MASK
#define DF_RC_MODE_MASK 0x0f
#endif

__local__ bfloat128 df_rc_buf[16];  // 16 * 128 BF16 = 2048 elems = 4 KiB VLM (small_vlm = 1!)
#if (DF_RC_MODE_MASK & 0x04)
__local__ float64 df_rc_d0[8];      // 2 KiB VLM (8 group-broadcast vectors for tiles 0..7 or 8..15)
__local__ float64 df_rc_d1[8];      // 2 KiB VLM
#endif

static inline minifloat256 df_rc_f8_safe(float64 e0, float64 o0, float64 e1, float64 o1) {
    const minifloat256 q = dm_f32_interleaved_to_f8_256(e0, o0, e1, o1);
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (uchar256)0x80, (uchar256)0x00, u);
    return *((const minifloat256*)&c);
}

#if (DF_RC_MODE_MASK & 0x04)
static inline float64 df_rc_ld_bf16_lin64(int5 coord, tensor t) {
    const uint64 u = v_u32_ld_tnsr_partial_b(coord, t, 63, 0, SW_UNPACK | SW_UNPCK_16_TO_32, (uint64)0);
    return as_float64(u << 16);
}

// Broadcast 8 consecutive scalars from group `grp` (0 or 1) of dual-group `dg` (compile-time 0..3)
// in `d_lin` (64 linear floats) so lane l gets scalar `d_lin[16*dg + 8*grp + (l >> 3)]`.
#define DF_BCAST_G8(d_lin, dg, grp_eq, grp_bit, shuf_g8, out_v) do {                                   \
    const float64 rep_ = v_f32_mov_dual_group_all_b((d_lin), DM_ALL_MASK, (dg), (dg), (dg), (dg),      \
                                                    DM_ALL_DG, (d_lin));                                \
    const float64 swp_ = v_f32_mov_group_b(rep_, DM_ALL_MASK, DM_SWAP_GRP, rep_);                      \
    const float64 all8_ = v_f32_sel_eq_i32_b((grp_bit), (int64)(grp_eq), rep_, swp_);                  \
    (out_v) = v_f32_shuffle_b(all8_, (shuf_g8), 0, all8_);                                             \
} while (0)

static inline float64 df_conv_tile(int tile, int r, int has_prev, int side, int fold_dq,
                                   float64 xs_cur, float64 xs_prev,
                                   float64 d0_b, float64 d1_b,
                                   tensor in0, tensor w_aux, tensor dq_sw,
                                   int write_bf16, int do_fp8, tensor out1,
                                   float64 amax_in) {
    const int c = tile << 7;
    float64_pair_t x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in0));
    if (fold_dq) {
        const float64 swe = v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, dq_sw);
        const float64 swo = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, dq_sw);
        x0.v1 *= xs_cur * swe;
        x0.v2 *= xs_cur * swo;
        x0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(x0));
    }
    const float64_pair_t b0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 0, side, 0, 0}, w_aux));
    float64_pair_t acc;
    acc.v1 = (b0.v1 + d0_b) * x0.v1;
    acc.v2 = (b0.v2 + d0_b) * x0.v2;
    if (has_prev) {
        float64_pair_t xp = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r - 1, 0, 0, 0}, in0));
        if (fold_dq) {
            const float64 swe = v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, dq_sw);
            const float64 swo = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, dq_sw);
            xp.v1 *= xs_prev * swe;
            xp.v2 *= xs_prev * swo;
            xp = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(xp));
        }
        const float64_pair_t b1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 1, side, 0, 0}, w_aux));
        acc.v1 = v_f32_mac_b(b1.v1 + d1_b, xp.v1, acc.v1);
        acc.v2 = v_f32_mac_b(b1.v2 + d1_b, xp.v2, acc.v2);
    }
    const bfloat128 ob = v_convert_f32_to_bf16_all_b(acc);
    if (write_bf16) {
        v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out1, ob);
    }
    if (do_fp8) {
        df_rc_buf[tile] = ob;
        const float64_pair_t q = v_convert_bf16_to_f32_all_b(ob);
        return v_f32_max_b(amax_in, v_f32_max_b(v_f32_abs_b(q.v1), v_f32_abs_b(q.v2)));
    }
    return amax_in;
}
#endif

void main(tensor in0, tensor in1, tensor w_aux, tensor dq_sx, tensor dq_sw,
          tensor out0, tensor out1, tensor out2, tensor out3, tensor dummy,
          float eps, float inv_d, int p0, int flags) {
    (void)dummy;
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode = flags & 3;
    const int fold_dq = (flags >> 2) & 1;
    const int add_res = (flags >> 3) & 1;
    const int write_bf16 = (flags >> 4) & 1;
    const int do_fp8 = (flags >> 5) & 1;
    (void)mode; (void)fold_dq; (void)add_res; (void)write_bf16; (void)do_fp8;

#if (DF_RC_MODE_MASK & 0x01)
    if (mode == 0) {
        // ---- Mode 0: Unshifted RMSNorm (H=2048) + Optional FP8 Dequant + Optional Residual Add + BF16/FP8 ----
        const uint64 lid = read_lane_id_4b_b();
        const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
        const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
        const int64 pick_hi = (int64)((lid >> 2) & 1u);

        for (int r = start[1]; r < end[1]; ++r) {
            float64 xs = 1.0f;
            if (fold_dq) {
                xs = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, dq_sx));
            }
            float64 sq0 = 0.0f, sq1 = 0.0f;
            if (!fold_dq && !add_res) {
#pragma nounroll
                for (int t = 0; t < 16; t += 2) {
                    const int c0 = t << 7;
                    const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c0,       r, 0, 0, 0}, in0);
                    const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, in0);
                    df_rc_buf[t]     = b0;
                    df_rc_buf[t + 1] = b1;
                    const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(b0);
                    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(b1);
                    sq0 = v_f32_mac_b(f0.v1, f0.v1, v_f32_mac_b(f0.v2, f0.v2, sq0));
                    sq1 = v_f32_mac_b(f1.v1, f1.v1, v_f32_mac_b(f1.v2, f1.v2, sq1));
                }
            } else if (!fold_dq && add_res) {
#pragma nounroll
                for (int t = 0; t < 16; t += 2) {
                    const int c0 = t << 7;
                    float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0,       r, 0, 0, 0}, in0));
                    float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, in0));
                    const float64_pair_t r0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0,       r, 0, 0, 0}, in1));
                    const float64_pair_t r1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, in1));
                    f0.v1 += r0.v1; f0.v2 += r0.v2;
                    f1.v1 += r1.v1; f1.v2 += r1.v2;
                    const bfloat128 b0 = v_convert_f32_to_bf16_all_b(f0);
                    const bfloat128 b1 = v_convert_f32_to_bf16_all_b(f1);
                    v_bf16_st_tnsr((int5){c0,       r, 0, 0, 0}, out0, b0);
                    v_bf16_st_tnsr((int5){c0 + 128, r, 0, 0, 0}, out0, b1);
                    df_rc_buf[t]     = b0;
                    df_rc_buf[t + 1] = b1;
                    const float64_pair_t q0 = v_convert_bf16_to_f32_all_b(b0);
                    const float64_pair_t q1 = v_convert_bf16_to_f32_all_b(b1);
                    sq0 = v_f32_mac_b(q0.v1, q0.v1, v_f32_mac_b(q0.v2, q0.v2, sq0));
                    sq1 = v_f32_mac_b(q1.v1, q1.v1, v_f32_mac_b(q1.v2, q1.v2, sq1));
                }
            } else {
#pragma nounroll
                for (int t = 0; t < 16; ++t) {
                    const int c = t << 7;
                    float64_pair_t f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in0));
                    f.v1 *= xs * v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, dq_sw);
                    f.v2 *= xs * v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, dq_sw);
                    bfloat128 b = v_convert_f32_to_bf16_all_b(f);
                    f = v_convert_bf16_to_f32_all_b(b);
                    if (add_res) {
                        const float64_pair_t rf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in1));
                        f.v1 += rf.v1; f.v2 += rf.v2;
                        b = v_convert_f32_to_bf16_all_b(f);
                        v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out0, b);
                        f = v_convert_bf16_to_f32_all_b(b);
                    }
                    df_rc_buf[t] = b;
                    sq0 = v_f32_mac_b(f.v1, f.v1, v_f32_mac_b(f.v2, f.v2, sq0));
                }
            }

            const float64 rrms = dm_rsqrt(dm_row_sum(sq0 + sq1) * inv_d + eps);
            float64 amax0 = 0.0f, amax1 = 0.0f;
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                const int c0 = t << 7;
                const int c1 = c0 + 128;
                const float64_pair_t w0 = dm_deinterleave_f32_128(
                    v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, w_aux),
                    v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, w_aux), shuf_eo, pick_hi);
                const float64_pair_t w1 = dm_deinterleave_f32_128(
                    v_f32_ld_tnsr_b((int5){c1,      0, 0, 0, 0}, w_aux),
                    v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, w_aux), shuf_eo, pick_hi);
                float64_pair_t f0 = v_convert_bf16_to_f32_all_b(df_rc_buf[t]);
                float64_pair_t f1 = v_convert_bf16_to_f32_all_b(df_rc_buf[t + 1]);
                f0.v1 = (f0.v1 * rrms) * w0.v1;
                f0.v2 = (f0.v2 * rrms) * w0.v2;
                f1.v1 = (f1.v1 * rrms) * w1.v1;
                f1.v2 = (f1.v2 * rrms) * w1.v2;
                const bfloat128 b0 = v_convert_f32_to_bf16_all_b(f0);
                const bfloat128 b1 = v_convert_f32_to_bf16_all_b(f1);
                if (write_bf16) {
                    v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, out1, b0);
                    v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, out1, b1);
                }
                if (do_fp8) {
                    df_rc_buf[t]     = b0;
                    df_rc_buf[t + 1] = b1;
                    const float64_pair_t q0 = v_convert_bf16_to_f32_all_b(b0);
                    const float64_pair_t q1 = v_convert_bf16_to_f32_all_b(b1);
                    amax0 = v_f32_max_b(amax0, v_f32_max_b(v_f32_abs_b(q0.v1), v_f32_abs_b(q0.v2)));
                    amax1 = v_f32_max_b(amax1, v_f32_max_b(v_f32_abs_b(q1.v1), v_f32_abs_b(q1.v2)));
                }
            }
            if (do_fp8) {
                const float64 amax = dm_row_max(v_f32_max_b(amax0, amax1));
                const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-12f);
                const float64 inv_s = sc_p.v2;
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out3, sc_p.v1, 0, 0);
#pragma nounroll
                for (int t = 0; t < 16; t += 2) {
                    const float64_pair_t pa = v_convert_bf16_to_f32_all_b(df_rc_buf[t]);
                    const float64_pair_t pb = v_convert_bf16_to_f32_all_b(df_rc_buf[t + 1]);
                    v_f8_st_tnsr((int5){t << 7, r, 0, 0, 0}, out2, df_rc_f8_safe(
                        pa.v1 * inv_s, pa.v2 * inv_s, pb.v1 * inv_s, pb.v2 * inv_s));
                }
            }
        }
    }
#endif

#if (DF_RC_MODE_MASK & 0x02)
    if (mode == 1) {
        // ---- Mode 1: Arbitrary-Width Streaming Per-Row BF16 -> Gaudi2-Safe FP8 E4M3-143 Quant ----
        const int D = get_dim_size(in0, 0);
        const int NQ256 = D >> 8;
        for (int r = start[1]; r < end[1]; ++r) {
            float64 mx0 = 0.0f, mx1 = 0.0f;
#pragma nounroll
            for (int q = 0; q < NQ256; ++q) {
                const int c0 = q << 8;
                const float64_pair_t a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0,       r, 0, 0, 0}, in0));
                const float64_pair_t b = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, in0));
                mx0 = v_f32_max_b(mx0, v_f32_max_b(v_f32_abs_b(a.v1), v_f32_abs_b(a.v2)));
                mx1 = v_f32_max_b(mx1, v_f32_max_b(v_f32_abs_b(b.v1), v_f32_abs_b(b.v2)));
            }
            const float64 amax = dm_row_max(v_f32_max_b(mx0, mx1));
            const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-12f);
            const float64 inv_s = sc_p.v2;
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out3, sc_p.v1, 0, 0);
#pragma nounroll
            for (int q = 0; q < NQ256; ++q) {
                const int c0 = q << 8;
                const float64_pair_t a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0,       r, 0, 0, 0}, in0));
                const float64_pair_t b = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, in0));
                v_f8_st_tnsr((int5){c0, r, 0, 0, 0}, out2, df_rc_f8_safe(
                    a.v1 * inv_s, a.v2 * inv_s, b.v1 * inv_s, b.v2 * inv_s));
            }
        }
    }
#endif

#if (DF_RC_MODE_MASK & 0x04)
    if (mode == 2) {
        // ---- Mode 2: 2-Tap DFlashGroupedConv (H=2048, G=128, group_size=16, block_size=8) ----
        // coeffs in1 [512, 8]: side*256 + tap*128 + g (dim 0 fastest).
        const int side = p0 & 1;
        const int c_off = side << 8;
        const uint64 lid = read_lane_id_4b_b();
        const int64 grp_bit = (int64)((lid >> 3) & 1u);
        const uint64 b_u = ((lid >> 3) | 0x80u) * 0x01010101u;
        const uchar256 shuf_g8 = *((const uchar256*)&b_u);

        for (int r = start[1]; r < end[1]; ++r) {
            const int has_prev = (r & 7) != 0;  // zero-padded at block position 0
            float64 xs_cur = 1.0f, xs_prev = 1.0f;
            if (fold_dq) {
                xs_cur = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, dq_sx));
                if (has_prev) {
                    xs_prev = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r - 1, 0, 0, 0}, dq_sx));
                }
            }
            float64 amax = 0.0f;

            // Process groups 0..63 (tiles 0..7) and 64..127 (tiles 8..15)
#pragma nounroll
            for (int hf = 0; hf < 2; ++hf) {
                const int g_base = hf << 6;
                const int t_base = hf << 3;
                const float64 d0_lin = df_rc_ld_bf16_lin64((int5){c_off + g_base,       r, 0, 0, 0}, in1);
                const float64 d1_lin = df_rc_ld_bf16_lin64((int5){c_off + 128 + g_base, r, 0, 0, 0}, in1);

                DF_BCAST_G8(d0_lin, 0, 0, grp_bit, shuf_g8, df_rc_d0[0]);
                DF_BCAST_G8(d1_lin, 0, 0, grp_bit, shuf_g8, df_rc_d1[0]);
                DF_BCAST_G8(d0_lin, 0, 1, grp_bit, shuf_g8, df_rc_d0[1]);
                DF_BCAST_G8(d1_lin, 0, 1, grp_bit, shuf_g8, df_rc_d1[1]);
                DF_BCAST_G8(d0_lin, 1, 0, grp_bit, shuf_g8, df_rc_d0[2]);
                DF_BCAST_G8(d1_lin, 1, 0, grp_bit, shuf_g8, df_rc_d1[2]);
                DF_BCAST_G8(d0_lin, 1, 1, grp_bit, shuf_g8, df_rc_d0[3]);
                DF_BCAST_G8(d1_lin, 1, 1, grp_bit, shuf_g8, df_rc_d1[3]);
                DF_BCAST_G8(d0_lin, 2, 0, grp_bit, shuf_g8, df_rc_d0[4]);
                DF_BCAST_G8(d1_lin, 2, 0, grp_bit, shuf_g8, df_rc_d1[4]);
                DF_BCAST_G8(d0_lin, 2, 1, grp_bit, shuf_g8, df_rc_d0[5]);
                DF_BCAST_G8(d1_lin, 2, 1, grp_bit, shuf_g8, df_rc_d1[5]);
                DF_BCAST_G8(d0_lin, 3, 0, grp_bit, shuf_g8, df_rc_d0[6]);
                DF_BCAST_G8(d1_lin, 3, 0, grp_bit, shuf_g8, df_rc_d1[6]);
                DF_BCAST_G8(d0_lin, 3, 1, grp_bit, shuf_g8, df_rc_d0[7]);
                DF_BCAST_G8(d1_lin, 3, 1, grp_bit, shuf_g8, df_rc_d1[7]);

#pragma nounroll
                for (int k = 0; k < 8; ++k) {
                    amax = df_conv_tile(t_base + k, r, has_prev, side, fold_dq, xs_cur, xs_prev,
                                        df_rc_d0[k], df_rc_d1[k], in0, w_aux, dq_sw,
                                        write_bf16, do_fp8, out1, amax);
                }
            }

            if (do_fp8) {
                const float64 amax_r = dm_row_max(amax);
                const float64_pair_t sc_p = dm_linear_scale(amax_r, 1.0e-12f);
                const float64 inv_s = sc_p.v2;
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out3, sc_p.v1, 0, 0);
#pragma nounroll
                for (int t = 0; t < 16; t += 2) {
                    const float64_pair_t pa = v_convert_bf16_to_f32_all_b(df_rc_buf[t]);
                    const float64_pair_t pb = v_convert_bf16_to_f32_all_b(df_rc_buf[t + 1]);
                    v_f8_st_tnsr((int5){t << 7, r, 0, 0, 0}, out2, df_rc_f8_safe(
                        pa.v1 * inv_s, pa.v2 * inv_s, pb.v1 * inv_s, pb.v2 * inv_s));
                }
            }
        }
    }
#endif

#if (DF_RC_MODE_MASK & 0x08)
    if (mode == 3) {
        // ---- Mode 3: Token Embedding Row Gather (embed_tokens BF16 [2048, V], block_ids I32 [R] -> out0 BF16 [2048, R]) ----
        for (int r = start[1]; r < end[1]; ++r) {
            const int tid = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, in1));
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                const int c0 = t << 7;
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c0,       tid, 0, 0, 0}, in0);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c0 + 128, tid, 0, 0, 0}, in0);
                v_bf16_st_tnsr((int5){c0,       r, 0, 0, 0}, out0, b0);
                v_bf16_st_tnsr((int5){c0 + 128, r, 0, 0, 0}, out0, b1);
            }
        }
    }
#endif
}
