// SPDX-License-Identifier: Apache-2.0
// Phase P3 V2 Fused Gaudi2 TPC-C Kernel for Qwen4-35B-A3B-Dflash2:
//   Mode 0 (flags & 3 == 0): Fused 2-Tap DFlashGroupedConv (side=1, optional FP8 dequant — single dq_sw load!)
//                            + Residual Add (h_res += conv_out) + Unshifted RMSNorm (H=2048) + Optional BF16/FP8!
//   Mode 1 (flags & 3 == 1): Fused Embed Gather + L0 Unshifted RMSNorm (H=2048) -> res_out + out_bf16!
//   Mode 2 (flags & 3 == 2): Fast 2x-Unrolled DFlashGroupedConv Prepare (side=0, zero VLM coeff spills, BF16/FP8)!
//   LUT-free (uses_hw_lut = 0), small_vlm = 1 (<= 16 KiB VLM), < 32 KiB .text.
//
// Tensors (12 <= 16 TPC limit, dim 0 fastest):
//   0 in_raw    Mode 0/2: BF16 [2048, 8]; Mode 1: embed_tokens BF16 [2048, V]
//   1 coeffs    Mode 0/2: BF16 [512, 8];  Mode 1: block_ids I32 [8]
//   2 conv_base Mode 0/2: BF16 [2048, 2, 2]; Mode 1: dummy
//   3 dq_sx     Mode 0 (fold_dq=1): F32 [1, 8]; else dummy
//   4 dq_sw     Mode 0 (fold_dq=1): F32 [2048] (s_int); else dummy
//   5 res_in    Mode 0: BF16 [2048, 8] (h_res); else dummy
//   6 norm_w    Mode 0/1: F32 [2048] (UNSHIFTED); Mode 2: dummy
//   7 res_out   Mode 0/1: BF16 [2048, 8] (updated h_res); Mode 2: dummy
//   8 out_bf16  BF16 [2048, 8] (written if write_bf16=1)
//   9 out_f8    F8   [2048, 8] (written if do_fp8=1)
//  10 out_sx    F32  [1, 8]    (written if do_fp8=1)
//  11 dummy     unused spare slot
//
// Scalar SRFs (3):
//   S0 float eps   (1e-6f)
//   S1 float inv_d (1.0f / 2048.0f)
//   S2 int   flags (bits 0..1: mode [0=conv+res+norm, 1=embed+norm, 2=fast conv_prep side=0];
//                   bit 2: fold_dq; bit 3: write_bf16; bit 4: do_fp8)
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 dfcr_buf[16];  // 4 KiB VLM (small_vlm = 1!)
__local__ float64   dfcr_d0[8];    // 2 KiB VLM
__local__ float64   dfcr_d1[8];    // 2 KiB VLM

static inline minifloat256 dfcr_f8_safe(float64 e0, float64 o0, float64 e1, float64 o1) {
    const minifloat256 q = dm_f32_interleaved_to_f8_256(e0, o0, e1, o1);
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (uchar256)0x80, (uchar256)0x00, u);
    return *((const minifloat256*)&c);
}

static inline float64 dfcr_ld_bf16_lin64(int5 coord, tensor t) {
    const uint64 u = v_u32_ld_tnsr_partial_b(coord, t, 63, 0, SW_UNPACK | SW_UNPCK_16_TO_32, (uint64)0);
    return as_float64(u << 16);
}

#define DFCR_BCAST_G8(d_lin, dg, grp_eq, grp_bit, shuf_g8, out_v) do {                                   \
    const float64 rep_ = v_f32_mov_dual_group_all_b((d_lin), DM_ALL_MASK, (dg), (dg), (dg), (dg),        \
                                                    DM_ALL_DG, (d_lin));                                  \
    const float64 swp_ = v_f32_mov_group_b(rep_, DM_ALL_MASK, DM_SWAP_GRP, rep_);                        \
    const float64 all8_ = v_f32_sel_eq_i32_b((grp_bit), (int64)(grp_eq), rep_, swp_);                    \
    (out_v) = v_f32_shuffle_b(all8_, (shuf_g8), 0, all8_);                                               \
} while (0)

#define DFCR_FILL_COEFFS(C_OFF, G_BASE) do {                                                             \
    const float64 d0_l_ = dfcr_ld_bf16_lin64((int5){(C_OFF) + (G_BASE),       r, 0, 0, 0}, coeffs);      \
    const float64 d1_l_ = dfcr_ld_bf16_lin64((int5){(C_OFF) + 128 + (G_BASE), r, 0, 0, 0}, coeffs);      \
    DFCR_BCAST_G8(d0_l_, 0, 0, grp_bit, shuf_g8, dfcr_d0[0]);                                            \
    DFCR_BCAST_G8(d1_l_, 0, 0, grp_bit, shuf_g8, dfcr_d1[0]);                                            \
    DFCR_BCAST_G8(d0_l_, 0, 1, grp_bit, shuf_g8, dfcr_d0[1]);                                            \
    DFCR_BCAST_G8(d1_l_, 0, 1, grp_bit, shuf_g8, dfcr_d1[1]);                                            \
    DFCR_BCAST_G8(d0_l_, 1, 0, grp_bit, shuf_g8, dfcr_d0[2]);                                            \
    DFCR_BCAST_G8(d1_l_, 1, 0, grp_bit, shuf_g8, dfcr_d1[2]);                                            \
    DFCR_BCAST_G8(d0_l_, 1, 1, grp_bit, shuf_g8, dfcr_d0[3]);                                            \
    DFCR_BCAST_G8(d1_l_, 1, 1, grp_bit, shuf_g8, dfcr_d1[3]);                                            \
    DFCR_BCAST_G8(d0_l_, 2, 0, grp_bit, shuf_g8, dfcr_d0[4]);                                            \
    DFCR_BCAST_G8(d1_l_, 2, 0, grp_bit, shuf_g8, dfcr_d1[4]);                                            \
    DFCR_BCAST_G8(d0_l_, 2, 1, grp_bit, shuf_g8, dfcr_d0[5]);                                            \
    DFCR_BCAST_G8(d1_l_, 2, 1, grp_bit, shuf_g8, dfcr_d1[5]);                                            \
    DFCR_BCAST_G8(d0_l_, 3, 0, grp_bit, shuf_g8, dfcr_d0[6]);                                            \
    DFCR_BCAST_G8(d1_l_, 3, 0, grp_bit, shuf_g8, dfcr_d1[6]);                                            \
    DFCR_BCAST_G8(d0_l_, 3, 1, grp_bit, shuf_g8, dfcr_d0[7]);                                            \
    DFCR_BCAST_G8(d1_l_, 3, 1, grp_bit, shuf_g8, dfcr_d1[7]);                                            \
} while (0)

static inline float64 dfcr_conv_res_tile(int tile, int r, int has_prev, int fold_dq,
                                         float64 xs_cur, float64 xs_prev,
                                         float64 d0_b, float64 d1_b,
                                         tensor in_raw, tensor conv_base, tensor dq_sw,
                                         tensor res_in, tensor res_out,
                                         float64 sq_acc) {
    const int c = tile << 7;
    float64_pair_t x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in_raw));
    float64 swe = 1.0f, swo = 1.0f;
    if (fold_dq) {
        // Single HBM load of dq_sw reused for BOTH current and prev tap (halves HBM traffic!)
        swe = v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, dq_sw);
        swo = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, dq_sw);
        x0.v1 *= xs_cur * swe;
        x0.v2 *= xs_cur * swo;
        x0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(x0));
    }
    const float64_pair_t b0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 0, 1, 0, 0}, conv_base));
    float64_pair_t acc;
    acc.v1 = (b0.v1 + d0_b) * x0.v1;
    acc.v2 = (b0.v2 + d0_b) * x0.v2;
    if (has_prev) {
        float64_pair_t xp = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r - 1, 0, 0, 0}, in_raw));
        if (fold_dq) {
            xp.v1 *= xs_prev * swe;
            xp.v2 *= xs_prev * swo;
            xp = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(xp));
        }
        const float64_pair_t b1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 1, 1, 0, 0}, conv_base));
        acc.v1 = v_f32_mac_b(b1.v1 + d1_b, xp.v1, acc.v1);
        acc.v2 = v_f32_mac_b(b1.v2 + d1_b, xp.v2, acc.v2);
    }
    const float64_pair_t conv_f = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(acc));
    const float64_pair_t res_f  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, res_in));
    float64_pair_t sum_f;
    sum_f.v1 = conv_f.v1 + res_f.v1;
    sum_f.v2 = conv_f.v2 + res_f.v2;
    const bfloat128 new_res = v_convert_f32_to_bf16_all_b(sum_f);
    v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, res_out, new_res);
    dfcr_buf[tile] = new_res;
    const float64_pair_t q = v_convert_bf16_to_f32_all_b(new_res);
    return v_f32_mac_b(q.v1, q.v1, v_f32_mac_b(q.v2, q.v2, sq_acc));
}

void main(tensor in_raw, tensor coeffs, tensor conv_base, tensor dq_sx, tensor dq_sw,
          tensor res_in, tensor norm_w, tensor res_out, tensor out_bf16,
          tensor out_f8, tensor out_sx, tensor dummy,
          float eps, float inv_d, int flags) {
    (void)dummy;
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode          = flags & 3;
    const int fold_dq       = (flags >> 2) & 1;
    const int write_bf16    = (flags >> 3) & 1;
    const int do_fp8        = (flags >> 4) & 1;
    const int is_blk4       = (flags >> 5) & 1;
    const int compact_draft = (flags >> 6) & 1;
    const int blk_mask      = is_blk4 ? 3 : 7;

    const uint64 lid = read_lane_id_4b_b();
    const int64 grp_bit = (int64)((lid >> 3) & 1u);
    const uint64 b_u = ((lid >> 3) | 0x80u) * 0x01010101u;
    const uchar256 shuf_g8 = *((const uchar256*)&b_u);

    if (mode == 2) {
        // ---- Mode 2: Fast 2x-Unrolled 2-Tap DFlashGroupedConv Prepare (side=0, zero dq overhead!) ----
        for (int r = start[1]; r < end[1]; ++r) {
            const int has_prev = (r & blk_mask) != 0;
            float64 amax0 = 0.0f, amax1 = 0.0f;
#pragma nounroll
            for (int hf = 0; hf < 2; ++hf) {
                const int g_base = hf << 6;
                const int t_base = hf << 3;
                DFCR_FILL_COEFFS(0, g_base);
                if (has_prev) {
#pragma nounroll
                    for (int k = 0; k < 8; k += 2) {
                        const int c0 = (t_base + k) << 7;
                        const int c1 = c0 + 128;
                        const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r,     0, 0, 0}, in_raw));
                        const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r,     0, 0, 0}, in_raw));
                        const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r - 1, 0, 0, 0}, in_raw));
                        const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r - 1, 0, 0, 0}, in_raw));
                        const float64_pair_t w0a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, conv_base));
                        const float64_pair_t w0b = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, conv_base));
                        const float64_pair_t w1a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, 1, 0, 0, 0}, conv_base));
                        const float64_pair_t w1b = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, 1, 0, 0, 0}, conv_base));
                        const float64 d0a = dfcr_d0[k], d0b = dfcr_d0[k + 1];
                        const float64 d1a = dfcr_d1[k], d1b = dfcr_d1[k + 1];
                        float64_pair_t a0 = {v_f32_mac_b(w1a.v1 + d1a, p0.v1, (w0a.v1 + d0a) * x0.v1),
                                             v_f32_mac_b(w1a.v2 + d1a, p0.v2, (w0a.v2 + d0a) * x0.v2)};
                        float64_pair_t a1 = {v_f32_mac_b(w1b.v1 + d1b, p1.v1, (w0b.v1 + d0b) * x1.v1),
                                             v_f32_mac_b(w1b.v2 + d1b, p1.v2, (w0b.v2 + d0b) * x1.v2)};
                        const bfloat128 ob0 = v_convert_f32_to_bf16_all_b(a0);
                        const bfloat128 ob1 = v_convert_f32_to_bf16_all_b(a1);
                        if (write_bf16) {
                            v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, out_bf16, ob0);
                            v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, out_bf16, ob1);
                        }
                        if (do_fp8) {
                            dfcr_buf[t_base + k]     = ob0;
                            dfcr_buf[t_base + k + 1] = ob1;
                            const float64_pair_t q0 = v_convert_bf16_to_f32_all_b(ob0);
                            const float64_pair_t q1 = v_convert_bf16_to_f32_all_b(ob1);
                            amax0 = v_f32_max_b(amax0, v_f32_max_b(v_f32_abs_b(q0.v1), v_f32_abs_b(q0.v2)));
                            amax1 = v_f32_max_b(amax1, v_f32_max_b(v_f32_abs_b(q1.v1), v_f32_abs_b(q1.v2)));
                        }
                    }
                } else {
#pragma nounroll
                    for (int k = 0; k < 8; k += 2) {
                        const int c0 = (t_base + k) << 7;
                        const int c1 = c0 + 128;
                        const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, in_raw));
                        const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, in_raw));
                        const float64_pair_t w0a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, conv_base));
                        const float64_pair_t w0b = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, conv_base));
                        const float64 d0a = dfcr_d0[k], d0b = dfcr_d0[k + 1];
                        float64_pair_t a0 = {(w0a.v1 + d0a) * x0.v1, (w0a.v2 + d0a) * x0.v2};
                        float64_pair_t a1 = {(w0b.v1 + d0b) * x1.v1, (w0b.v2 + d0b) * x1.v2};
                        const bfloat128 ob0 = v_convert_f32_to_bf16_all_b(a0);
                        const bfloat128 ob1 = v_convert_f32_to_bf16_all_b(a1);
                        if (write_bf16) {
                            v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, out_bf16, ob0);
                            v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, out_bf16, ob1);
                        }
                        if (do_fp8) {
                            dfcr_buf[t_base + k]     = ob0;
                            dfcr_buf[t_base + k + 1] = ob1;
                            const float64_pair_t q0 = v_convert_bf16_to_f32_all_b(ob0);
                            const float64_pair_t q1 = v_convert_bf16_to_f32_all_b(ob1);
                            amax0 = v_f32_max_b(amax0, v_f32_max_b(v_f32_abs_b(q0.v1), v_f32_abs_b(q0.v2)));
                            amax1 = v_f32_max_b(amax1, v_f32_max_b(v_f32_abs_b(q1.v1), v_f32_abs_b(q1.v2)));
                        }
                    }
                }
            }
            if (do_fp8) {
                const float64 amax = dm_row_max(v_f32_max_b(amax0, amax1));
                const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-12f);
                const float64 inv_s = sc_p.v2;
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out_sx, sc_p.v1, 0, 0);
#pragma nounroll
                for (int t = 0; t < 16; t += 2) {
                    const float64_pair_t pa = v_convert_bf16_to_f32_all_b(dfcr_buf[t]);
                    const float64_pair_t pb = v_convert_bf16_to_f32_all_b(dfcr_buf[t + 1]);
                    v_f8_st_tnsr((int5){t << 7, r, 0, 0, 0}, out_f8, dfcr_f8_safe(
                        pa.v1 * inv_s, pa.v2 * inv_s, pb.v1 * inv_s, pb.v2 * inv_s));
                }
            }
        }
        return;
    }

    const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
    const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
    const int64 pick_hi = (int64)((lid >> 2) & 1u);

    for (int idx = start[1]; idx < end[1]; ++idx) {
        float64 sq0 = 0.0f, sq1 = 0.0f;

        int r = idx;
        int out_r = idx;
        if (mode == 0) {
            int t_in_blk;
            if (compact_draft) {
                const int D_blk = is_blk4 ? 3 : 7;
                const int bi    = idx / D_blk;
                const int d     = idx - bi * D_blk;
                t_in_blk        = d + 1;
                r               = is_blk4 ? ((bi << 2) + t_in_blk) : ((bi << 3) + t_in_blk);
                out_r           = idx;
            } else {
                t_in_blk = r & blk_mask;
            }
            const int has_prev = (t_in_blk != 0);
            float64 xs_cur = 1.0f, xs_prev = 1.0f;
            if (fold_dq) {
                xs_cur = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, dq_sx));
                if (has_prev) {
                    xs_prev = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r - 1, 0, 0, 0}, dq_sx));
                }
            }
#pragma nounroll
            for (int hf = 0; hf < 2; ++hf) {
                const int g_base = hf << 6;
                const int t_base = hf << 3;
                DFCR_FILL_COEFFS(256, g_base);
#pragma nounroll
                for (int k = 0; k < 8; ++k) {
                    const float64 sq_next = dfcr_conv_res_tile(
                        t_base + k, r, has_prev, fold_dq, xs_cur, xs_prev,
                        dfcr_d0[k], dfcr_d1[k], in_raw, conv_base, dq_sw, res_in, res_out,
                        (k & 1) ? sq1 : sq0);
                    if (k & 1) sq1 = sq_next;
                    else       sq0 = sq_next;
                }
            }
        } else {
            const int tid = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, coeffs));
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                const int c0 = t << 7;
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c0,       tid, 0, 0, 0}, in_raw);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c0 + 128, tid, 0, 0, 0}, in_raw);
                v_bf16_st_tnsr((int5){c0,       r, 0, 0, 0}, res_out, b0);
                v_bf16_st_tnsr((int5){c0 + 128, r, 0, 0, 0}, res_out, b1);
                dfcr_buf[t]     = b0;
                dfcr_buf[t + 1] = b1;
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(b0);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(b1);
                sq0 = v_f32_mac_b(f0.v1, f0.v1, v_f32_mac_b(f0.v2, f0.v2, sq0));
                sq1 = v_f32_mac_b(f1.v1, f1.v1, v_f32_mac_b(f1.v2, f1.v2, sq1));
            }
        }

        const float64 rrms = dm_rsqrt(dm_row_sum(sq0 + sq1) * inv_d + eps);
        float64 amax0 = 0.0f, amax1 = 0.0f;
#pragma nounroll
        for (int t = 0; t < 16; t += 2) {
            const int c0 = t << 7;
            const int c1 = c0 + 128;
            const float64_pair_t w0 = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){c0,      0, 0, 0, 0}, norm_w),
                v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, norm_w), shuf_eo, pick_hi);
            const float64_pair_t w1 = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){c1,      0, 0, 0, 0}, norm_w),
                v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, norm_w), shuf_eo, pick_hi);
            float64_pair_t f0 = v_convert_bf16_to_f32_all_b(dfcr_buf[t]);
            float64_pair_t f1 = v_convert_bf16_to_f32_all_b(dfcr_buf[t + 1]);
            f0.v1 = (f0.v1 * rrms) * w0.v1;
            f0.v2 = (f0.v2 * rrms) * w0.v2;
            f1.v1 = (f1.v1 * rrms) * w1.v1;
            f1.v2 = (f1.v2 * rrms) * w1.v2;
            const bfloat128 b0 = v_convert_f32_to_bf16_all_b(f0);
            const bfloat128 b1 = v_convert_f32_to_bf16_all_b(f1);
            if (write_bf16) {
                v_bf16_st_tnsr((int5){c0, out_r, 0, 0, 0}, out_bf16, b0);
                v_bf16_st_tnsr((int5){c1, out_r, 0, 0, 0}, out_bf16, b1);
            }
            if (do_fp8) {
                dfcr_buf[t]     = b0;
                dfcr_buf[t + 1] = b1;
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
            v_f32_st_tnsr_partial((int5){0, out_r, 0, 0, 0}, out_sx, sc_p.v1, 0, 0);
#pragma nounroll
            for (int t = 0; t < 16; t += 2) {
                const float64_pair_t pa = v_convert_bf16_to_f32_all_b(dfcr_buf[t]);
                const float64_pair_t pb = v_convert_bf16_to_f32_all_b(dfcr_buf[t + 1]);
                v_f8_st_tnsr((int5){t << 7, out_r, 0, 0, 0}, out_f8, dfcr_f8_safe(
                    pa.v1 * inv_s, pa.v2 * inv_s, pb.v1 * inv_s, pb.v2 * inv_s));
            }
        }
    }
}
