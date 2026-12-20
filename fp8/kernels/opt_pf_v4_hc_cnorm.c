// SPDX-License-Identifier: Apache-2.0
// Prefill-V4 Track A1: Zero-Branch Software-Pipelined SRAM-Tiled HC Combine + Grouped GemmaRMSNorm
// + Fast Pipelined FP8 Block-Out De-Scale (`gdn.out` / `qsa.o`) + Fast Pipelined BF16->FP8 Quant (`hc.down`).
//
// Supported flags (bitmask):
//   bit 0 (1):  do_combine  (x_res_out = x_res_in + alpha_in * block_out)
//   bit 1 (2):  do_norm     (x_norm = GemmaRMSNorm4(x_res) * w_p1)
//   bit 2 (4):  do_quant    (x_norm_f8, x_norm_s = dynamic per-row FP8 E4M3-143 of x_norm)
//   bit 5 (32): do_blk_ds   (descale FP8-MME block_out using blk_row_s[r] * blk_col_s[c])
//
// Key V4 wins over opt_pf_hc_combine_norm.c:
//   - Dedicated zero-branch 8-wide burst + software-pipelined fast paths for BOTH BF16 & FP8 block_out
//     AND BOTH BF16 & FP8 x_norm quant (flags in {2, 3, 6, 7, 35, 39})!
//   - Designed for SRAM-resident x_norm / x_norm_f8 / x_norm_s (T_tile = 256 or 512), eliminating 64-96 MiB HBM writes/HC!
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 hc_w_bf[64];     // 16 KiB VLM: preloaded BF16 (1+w)
__local__ bfloat128 hc_x_buf[64];    // 16 KiB VLM: row x_res / x_norm cache
__local__ bfloat128 hc_blk_buf[16];  //  4 KiB VLM: row block_out cache
__local__ bfloat128 hc_bws_bf[16];   //  4 KiB VLM: preloaded BF16 block_out col scales

static inline minifloat256 q4_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

static inline float64 pack_bf16_pairs(float64 d) {
    const bfloat128 b = convert_float128_to_bfloat128((float128){d, d}, SW_RHNE);
    return *((const float64*)&b);
}

#define PACK4_RSQRT_BF16(sq_b, shf_c4, shf_c2, shf_c1, inv_h, eps, rg_bf) do {                   \
    float64 _t0 = 0.0f, _t1 = 0.0f, _t2 = 0.0f, _t3 = 0.0f;                                      \
    float64 _s0 = (sq_b)[0], _s1 = (sq_b)[1], _s2 = (sq_b)[2], _s3 = (sq_b)[3];                  \
    _s0 += v_f32_mov_dual_group_all_b(_s0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _t0);             \
    _s1 += v_f32_mov_dual_group_all_b(_s1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _t1);             \
    _s2 += v_f32_mov_dual_group_all_b(_s2, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _t2);             \
    _s3 += v_f32_mov_dual_group_all_b(_s3, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _t3);             \
    _s0 += v_f32_mov_dual_group_all_b(_s0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _t0);             \
    _s1 += v_f32_mov_dual_group_all_b(_s1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _t1);             \
    _s2 += v_f32_mov_dual_group_all_b(_s2, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _t2);             \
    _s3 += v_f32_mov_dual_group_all_b(_s3, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _t3);             \
    float64 _s4 = _s0;                                                                           \
    _s4 = v_f32_mov_dual_group_all_b(_s1, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), _s4);         \
    _s4 = v_f32_mov_dual_group_all_b(_s2, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), _s4);         \
    _s4 = v_f32_mov_dual_group_all_b(_s3, DM_ALL_MASK, 0, 0, 0, 3, MkWrA(0,0,0,3), _s4);         \
    _s4 += v_f32_mov_group_b(_s4, DM_ALL_MASK, DM_SWAP_GRP, _t0);                                \
    _t0 = v_f32_shuffle_b(_s4, (shf_c4), 0, _t0); _s4 += _t0;                                    \
    _t0 = v_f32_shuffle_b(_s4, (shf_c2), 0, _t0); _s4 += _t0;                                    \
    _t0 = v_f32_shuffle_b(_s4, (shf_c1), 0, _t0); _s4 += _t0;                                    \
    const float64 _v4 = _s4 * (inv_h) + (eps);                                                   \
    float64 _e4 = as_float64((int64)0x5f375a86 - (as_int64(_v4) >> 1));                          \
    const float64 _hv4 = _v4 * 0.5f, _c15 = 1.5f;                                                \
    _e4 = _e4 * v_f32_mac_b(_hv4, _e4 * _e4, _c15, SW_NEG);                                      \
    _e4 = _e4 * v_f32_mac_b(_hv4, _e4 * _e4, _c15, SW_NEG);                                      \
    const float64 _pk = pack_bf16_pairs(_e4);                                                    \
    (rg_bf)[0] = as_bfloat128(v_f32_mov_dual_group_all_b(_pk, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, _pk)); \
    (rg_bf)[1] = as_bfloat128(v_f32_mov_dual_group_all_b(_pk, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, _pk)); \
    (rg_bf)[2] = as_bfloat128(v_f32_mov_dual_group_all_b(_pk, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, _pk)); \
    (rg_bf)[3] = as_bfloat128(v_f32_mov_dual_group_all_b(_pk, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, _pk)); \
} while (0)

static inline void emit_xnorm_f8_row(tensor x_norm_f8, tensor x_norm_s, int r,
                                     bfloat128 m0, bfloat128 m1,
                                     uchar256 shf_c4, uchar256 shf_c2, uchar256 shf_c1) {
    const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(m0, m1));
    float64 v = v_f32_max_b(mf.v1, mf.v2);
    float64 t = 0.0f;
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, t));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, shf_c4, 0, t));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, shf_c2, 0, t));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, shf_c1, 0, t));
    const float64 sc = v_f32_max_b(v * (1.0f / 240.0f), 1.0e-12f);
    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, x_norm_s, sc, 0, 0);
    float64 iv = as_float64((int64)0x7eeeeeee - as_int64(sc));
    const float64 c2 = 2.0f;
    iv = iv * v_f32_mac_b(sc, iv, c2, SW_NEG);
    iv = iv * v_f32_mac_b(sc, iv, c2, SW_NEG);
    const bfloat128 inv_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){iv, iv});
    const bfloat128 c_n240 = (bfloat128)(-240.0f), c_p240 = (bfloat128)240.0f;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 16; ++k) {
        const int b = k << 2;
        const bfloat128 q0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(hc_x_buf[b + 0], inv_bf), c_n240), c_p240);
        const bfloat128 q1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(hc_x_buf[b + 1], inv_bf), c_n240), c_p240);
        const bfloat128 q2 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(hc_x_buf[b + 2], inv_bf), c_n240), c_p240);
        const bfloat128 q3 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(hc_x_buf[b + 3], inv_bf), c_n240), c_p240);
        minifloat256 f0, f1;
        DM_BF16_QUAD_TO_F8_256(q0, q1, q2, q3, f0, f1);
        v_f8_st_tnsr((int5){(k << 9) +   0, r, 0, 0, 0}, x_norm_f8, q4_clear_neg0_f8(f0));
        v_f8_st_tnsr((int5){(k << 9) + 256, r, 0, 0, 0}, x_norm_f8, q4_clear_neg0_f8(f1));
    }
}

void main(tensor x_res_in, tensor block_out, tensor alpha_in, tensor w_p1,
          tensor blk_row_s, tensor blk_col_s,
          tensor x_res_out, tensor x_norm, tensor x_norm_f8, tensor x_norm_s,
          float eps, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int do_combine = flags & 1;
    const int do_norm    = (flags >> 1) & 1;
    const int do_quant   = (flags >> 2) & 1;
    const int do_blk_ds  = (flags >> 5) & 1;

    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8 = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 shf_c4 = *((const uchar256*)&c4_u);
    const uchar256 shf_c2 = *((const uchar256*)&c2_u);
    const uchar256 shf_c1 = *((const uchar256*)&c1_u);

    if (do_norm) {
        const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
        const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
        const int64 pick_hi = (int64)((lid >> 2) & 1u);
        #pragma clang loop unroll(disable)
        for (int t = 0; t < 64; ++t) {
            const int c = t << 7;
            const float64_pair_t p = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, w_p1),
                v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, w_p1), shuf_eo, pick_hi);
            hc_w_bf[t] = v_convert_f32_to_bf16_all_b(p);
        }
    }
    if (do_combine && do_blk_ds) {
        #pragma clang loop unroll(disable)
        for (int t = 0; t < 16; ++t) {
            const int c = t << 7;
            const float64_pair_t sp = {
                v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, blk_col_s),
                v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, blk_col_s)
            };
            hc_bws_bf[t] = v_convert_f32_to_bf16_all_b(sp);
        }
    }

    const float inv_h = 1.0f / 2048.0f;
    const float128 zf = {0.0f, 0.0f};

    // =========================================================================
    // PIPELINED FAST PATH: do_combine && do_norm (flags in {3, 7, 35, 39})
    //   Covers 100% of steady-state HC1 & HC2 (both BF16 & FP8 block_out, both BF16 & FP8 hc_down)!
    // =========================================================================
    if (do_combine && do_norm) {
        #pragma clang loop unroll(disable)
        for (int r = start[1]; r < end[1]; r += 4) {
            prefetch((__global__ void*)gen_addr((int5){0, r, 0, 0, 0}, alpha_in));
            if (do_blk_ds) prefetch((__global__ void*)gen_addr((int5){0, r, 0, 0, 0}, blk_row_s));
        }
        #pragma clang loop unroll(disable)
        for (int r = start[1]; r < end[1]; ++r) {
            const float bs = do_blk_ds
                ? s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, blk_row_s))
                : 1.0f;
            const float a0 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, alpha_in)) * bs;
            const float a1 = s_f32_ld_g((__global__ float*)gen_addr((int5){1, r, 0, 0, 0}, alpha_in)) * bs;
            const float a2 = s_f32_ld_g((__global__ float*)gen_addr((int5){2, r, 0, 0, 0}, alpha_in)) * bs;
            const float a3 = s_f32_ld_g((__global__ float*)gen_addr((int5){3, r, 0, 0, 0}, alpha_in)) * bs;
            const bfloat128 ab_arr[4] = {(bfloat128)a0, (bfloat128)a1, (bfloat128)a2, (bfloat128)a3};

            // 8-wide burst load of block_out (+ fused col descale when do_blk_ds=1!)
            if (do_blk_ds) {
                #pragma clang loop unroll(disable)
                for (int t = 0; t < 16; t += 8) {
                    const int c = t << 7;
                    const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c +   0, r, 0, 0, 0}, block_out);
                    const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, block_out);
                    const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, block_out);
                    const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){c + 384, r, 0, 0, 0}, block_out);
                    const bfloat128 b4 = v_bf16_ld_tnsr_b((int5){c + 512, r, 0, 0, 0}, block_out);
                    const bfloat128 b5 = v_bf16_ld_tnsr_b((int5){c + 640, r, 0, 0, 0}, block_out);
                    const bfloat128 b6 = v_bf16_ld_tnsr_b((int5){c + 768, r, 0, 0, 0}, block_out);
                    const bfloat128 b7 = v_bf16_ld_tnsr_b((int5){c + 896, r, 0, 0, 0}, block_out);
                    hc_blk_buf[t + 0] = v_bf16_mul_b(b0, hc_bws_bf[t + 0]);
                    hc_blk_buf[t + 1] = v_bf16_mul_b(b1, hc_bws_bf[t + 1]);
                    hc_blk_buf[t + 2] = v_bf16_mul_b(b2, hc_bws_bf[t + 2]);
                    hc_blk_buf[t + 3] = v_bf16_mul_b(b3, hc_bws_bf[t + 3]);
                    hc_blk_buf[t + 4] = v_bf16_mul_b(b4, hc_bws_bf[t + 4]);
                    hc_blk_buf[t + 5] = v_bf16_mul_b(b5, hc_bws_bf[t + 5]);
                    hc_blk_buf[t + 6] = v_bf16_mul_b(b6, hc_bws_bf[t + 6]);
                    hc_blk_buf[t + 7] = v_bf16_mul_b(b7, hc_bws_bf[t + 7]);
                }
            } else {
                #pragma clang loop unroll(disable)
                for (int t = 0; t < 16; t += 8) {
                    const int c = t << 7;
                    const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c +   0, r, 0, 0, 0}, block_out);
                    const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, block_out);
                    const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, block_out);
                    const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){c + 384, r, 0, 0, 0}, block_out);
                    const bfloat128 b4 = v_bf16_ld_tnsr_b((int5){c + 512, r, 0, 0, 0}, block_out);
                    const bfloat128 b5 = v_bf16_ld_tnsr_b((int5){c + 640, r, 0, 0, 0}, block_out);
                    const bfloat128 b6 = v_bf16_ld_tnsr_b((int5){c + 768, r, 0, 0, 0}, block_out);
                    const bfloat128 b7 = v_bf16_ld_tnsr_b((int5){c + 896, r, 0, 0, 0}, block_out);
                    hc_blk_buf[t + 0] = b0; hc_blk_buf[t + 1] = b1;
                    hc_blk_buf[t + 2] = b2; hc_blk_buf[t + 3] = b3;
                    hc_blk_buf[t + 4] = b4; hc_blk_buf[t + 5] = b5;
                    hc_blk_buf[t + 6] = b6; hc_blk_buf[t + 7] = b7;
                }
            }

            // Pass 1: Software-pipelined x_res_in loads + combine + store x_res_out + sq sum
            float64 sq_b[4];
            bfloat128 x0 = v_bf16_ld_tnsr_b((int5){  0, r, 0, 0, 0}, x_res_in);
            bfloat128 x1 = v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, x_res_in);
            bfloat128 x2 = v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, x_res_in);
            bfloat128 x3 = v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, x_res_in);

            #pragma clang loop unroll(disable)
            for (int g = 0; g < 4; ++g) {
                const int g_tile = g << 4;
                const int g_col  = g << 11;
                const bfloat128 ab = ab_arr[g];
                float128 sq0 = zf, sq1 = zf, sq2 = zf, sq3 = zf;

                #pragma clang loop unroll(disable)
                for (int t = 0; t < 16; t += 4) {
                    const int c = g_col + (t << 7);
                    const int cn = (c < 7680) ? (c + 512) : c;
                    const bfloat128 nx0 = v_bf16_ld_tnsr_b((int5){cn +   0, r, 0, 0, 0}, x_res_in);
                    const bfloat128 nx1 = v_bf16_ld_tnsr_b((int5){cn + 128, r, 0, 0, 0}, x_res_in);
                    const bfloat128 nx2 = v_bf16_ld_tnsr_b((int5){cn + 256, r, 0, 0, 0}, x_res_in);
                    const bfloat128 nx3 = v_bf16_ld_tnsr_b((int5){cn + 384, r, 0, 0, 0}, x_res_in);

                    const bfloat128 h0 = v_bf16_mac_b(hc_blk_buf[t + 0], ab, x0);
                    const bfloat128 h1 = v_bf16_mac_b(hc_blk_buf[t + 1], ab, x1);
                    const bfloat128 h2 = v_bf16_mac_b(hc_blk_buf[t + 2], ab, x2);
                    const bfloat128 h3 = v_bf16_mac_b(hc_blk_buf[t + 3], ab, x3);

                    v_bf16_st_tnsr((int5){c +   0, r, 0, 0, 0}, x_res_out, h0);
                    v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, x_res_out, h1);
                    v_bf16_st_tnsr((int5){c + 256, r, 0, 0, 0}, x_res_out, h2);
                    v_bf16_st_tnsr((int5){c + 384, r, 0, 0, 0}, x_res_out, h3);

                    hc_x_buf[g_tile + t + 0] = h0;
                    hc_x_buf[g_tile + t + 1] = h1;
                    hc_x_buf[g_tile + t + 2] = h2;
                    hc_x_buf[g_tile + t + 3] = h3;

                    sq0 = v_bf16_mac_acc32_b(h0, h0, sq0, (e_no_negation) << 1);
                    sq1 = v_bf16_mac_acc32_b(h1, h1, sq1, (e_no_negation) << 1);
                    sq2 = v_bf16_mac_acc32_b(h2, h2, sq2, (e_no_negation) << 1);
                    sq3 = v_bf16_mac_acc32_b(h3, h3, sq3, (e_no_negation) << 1);

                    x0 = nx0; x1 = nx1; x2 = nx2; x3 = nx3;
                }
                sq_b[g] = ((sq0.v1 + sq1.v1) + (sq2.v1 + sq3.v1)) + ((sq0.v2 + sq1.v2) + (sq2.v2 + sq3.v2));
            }

            bfloat128 rg_bf[4];
            PACK4_RSQRT_BF16(sq_b, shf_c4, shf_c2, shf_c1, inv_h, eps, rg_bf);

            if (!do_quant) {
                #pragma clang loop unroll(disable)
                for (int g = 0; g < 4; ++g) {
                    const int g_tile = g << 4;
                    const bfloat128 rg = rg_bf[g];
                    #pragma clang loop unroll(disable)
                    for (int t = 0; t < 16; t += 4) {
                        const int i0 = g_tile + t, c0 = i0 << 7;
                        const bfloat128 n0 = v_bf16_mul_b(hc_x_buf[i0 + 0], v_bf16_mul_b(hc_w_bf[i0 + 0], rg));
                        const bfloat128 n1 = v_bf16_mul_b(hc_x_buf[i0 + 1], v_bf16_mul_b(hc_w_bf[i0 + 1], rg));
                        const bfloat128 n2 = v_bf16_mul_b(hc_x_buf[i0 + 2], v_bf16_mul_b(hc_w_bf[i0 + 2], rg));
                        const bfloat128 n3 = v_bf16_mul_b(hc_x_buf[i0 + 3], v_bf16_mul_b(hc_w_bf[i0 + 3], rg));
                        v_bf16_st_tnsr((int5){c0 +   0, r, 0, 0, 0}, x_norm, n0);
                        v_bf16_st_tnsr((int5){c0 + 128, r, 0, 0, 0}, x_norm, n1);
                        v_bf16_st_tnsr((int5){c0 + 256, r, 0, 0, 0}, x_norm, n2);
                        v_bf16_st_tnsr((int5){c0 + 384, r, 0, 0, 0}, x_norm, n3);
                    }
                }
            } else {
                bfloat128 m0 = (bfloat128)0.0f, m1 = (bfloat128)0.0f;
                #pragma clang loop unroll(disable)
                for (int g = 0; g < 4; ++g) {
                    const int g_tile = g << 4;
                    const bfloat128 rg = rg_bf[g];
                    #pragma clang loop unroll(disable)
                    for (int t = 0; t < 16; t += 4) {
                        const int i0 = g_tile + t, c0 = i0 << 7;
                        const bfloat128 n0 = v_bf16_mul_b(hc_x_buf[i0 + 0], v_bf16_mul_b(hc_w_bf[i0 + 0], rg));
                        const bfloat128 n1 = v_bf16_mul_b(hc_x_buf[i0 + 1], v_bf16_mul_b(hc_w_bf[i0 + 1], rg));
                        const bfloat128 n2 = v_bf16_mul_b(hc_x_buf[i0 + 2], v_bf16_mul_b(hc_w_bf[i0 + 2], rg));
                        const bfloat128 n3 = v_bf16_mul_b(hc_x_buf[i0 + 3], v_bf16_mul_b(hc_w_bf[i0 + 3], rg));
                        v_bf16_st_tnsr((int5){c0 +   0, r, 0, 0, 0}, x_norm, n0);
                        v_bf16_st_tnsr((int5){c0 + 128, r, 0, 0, 0}, x_norm, n1);
                        v_bf16_st_tnsr((int5){c0 + 256, r, 0, 0, 0}, x_norm, n2);
                        v_bf16_st_tnsr((int5){c0 + 384, r, 0, 0, 0}, x_norm, n3);
                        hc_x_buf[i0 + 0] = n0; hc_x_buf[i0 + 1] = n1;
                        hc_x_buf[i0 + 2] = n2; hc_x_buf[i0 + 3] = n3;
                        m0 = v_bf16_max_b(m0, v_bf16_max_b(v_bf16_abs_b(n0), v_bf16_abs_b(n1)));
                        m1 = v_bf16_max_b(m1, v_bf16_max_b(v_bf16_abs_b(n2), v_bf16_abs_b(n3)));
                    }
                }
                emit_xnorm_f8_row(x_norm_f8, x_norm_s, r, m0, m1, shf_c4, shf_c2, shf_c1);
            }
        }
        return;
    }

    // =========================================================================
    // PIPELINED NORM-ONLY PATH: !do_combine && do_norm (flags in {2, 6}: L0 & L1 HC1!)
    // =========================================================================
    if (!do_combine && do_norm) {
        #pragma clang loop unroll(disable)
        for (int r = start[1]; r < end[1]; ++r) {
            float64 sq_b[4];
            bfloat128 x0 = v_bf16_ld_tnsr_b((int5){  0, r, 0, 0, 0}, x_res_in);
            bfloat128 x1 = v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, x_res_in);
            bfloat128 x2 = v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, x_res_in);
            bfloat128 x3 = v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, x_res_in);
            #pragma clang loop unroll(disable)
            for (int g = 0; g < 4; ++g) {
                const int g_tile = g << 4, g_col = g << 11;
                float128 sq0 = zf, sq1 = zf, sq2 = zf, sq3 = zf;
                #pragma clang loop unroll(disable)
                for (int t = 0; t < 16; t += 4) {
                    const int c = g_col + (t << 7);
                    const int cn = (c < 7680) ? (c + 512) : c;
                    const bfloat128 nx0 = v_bf16_ld_tnsr_b((int5){cn +   0, r, 0, 0, 0}, x_res_in);
                    const bfloat128 nx1 = v_bf16_ld_tnsr_b((int5){cn + 128, r, 0, 0, 0}, x_res_in);
                    const bfloat128 nx2 = v_bf16_ld_tnsr_b((int5){cn + 256, r, 0, 0, 0}, x_res_in);
                    const bfloat128 nx3 = v_bf16_ld_tnsr_b((int5){cn + 384, r, 0, 0, 0}, x_res_in);
                    hc_x_buf[g_tile + t + 0] = x0; hc_x_buf[g_tile + t + 1] = x1;
                    hc_x_buf[g_tile + t + 2] = x2; hc_x_buf[g_tile + t + 3] = x3;
                    sq0 = v_bf16_mac_acc32_b(x0, x0, sq0, (e_no_negation) << 1);
                    sq1 = v_bf16_mac_acc32_b(x1, x1, sq1, (e_no_negation) << 1);
                    sq2 = v_bf16_mac_acc32_b(x2, x2, sq2, (e_no_negation) << 1);
                    sq3 = v_bf16_mac_acc32_b(x3, x3, sq3, (e_no_negation) << 1);
                    x0 = nx0; x1 = nx1; x2 = nx2; x3 = nx3;
                }
                sq_b[g] = ((sq0.v1 + sq1.v1) + (sq2.v1 + sq3.v1)) + ((sq0.v2 + sq1.v2) + (sq2.v2 + sq3.v2));
            }
            bfloat128 rg_bf[4];
            PACK4_RSQRT_BF16(sq_b, shf_c4, shf_c2, shf_c1, inv_h, eps, rg_bf);
            bfloat128 m0 = (bfloat128)0.0f, m1 = (bfloat128)0.0f;
            #pragma clang loop unroll(disable)
            for (int g = 0; g < 4; ++g) {
                const int g_tile = g << 4;
                const bfloat128 rg = rg_bf[g];
                #pragma clang loop unroll(disable)
                for (int t = 0; t < 16; t += 4) {
                    const int i0 = g_tile + t, c0 = i0 << 7;
                    const bfloat128 n0 = v_bf16_mul_b(hc_x_buf[i0 + 0], v_bf16_mul_b(hc_w_bf[i0 + 0], rg));
                    const bfloat128 n1 = v_bf16_mul_b(hc_x_buf[i0 + 1], v_bf16_mul_b(hc_w_bf[i0 + 1], rg));
                    const bfloat128 n2 = v_bf16_mul_b(hc_x_buf[i0 + 2], v_bf16_mul_b(hc_w_bf[i0 + 2], rg));
                    const bfloat128 n3 = v_bf16_mul_b(hc_x_buf[i0 + 3], v_bf16_mul_b(hc_w_bf[i0 + 3], rg));
                    v_bf16_st_tnsr((int5){c0 +   0, r, 0, 0, 0}, x_norm, n0);
                    v_bf16_st_tnsr((int5){c0 + 128, r, 0, 0, 0}, x_norm, n1);
                    v_bf16_st_tnsr((int5){c0 + 256, r, 0, 0, 0}, x_norm, n2);
                    v_bf16_st_tnsr((int5){c0 + 384, r, 0, 0, 0}, x_norm, n3);
                    if (do_quant) {
                        hc_x_buf[i0 + 0] = n0; hc_x_buf[i0 + 1] = n1;
                        hc_x_buf[i0 + 2] = n2; hc_x_buf[i0 + 3] = n3;
                        m0 = v_bf16_max_b(m0, v_bf16_max_b(v_bf16_abs_b(n0), v_bf16_abs_b(n1)));
                        m1 = v_bf16_max_b(m1, v_bf16_max_b(v_bf16_abs_b(n2), v_bf16_abs_b(n3)));
                    }
                }
            }
            if (do_quant) emit_xnorm_f8_row(x_norm_f8, x_norm_s, r, m0, m1, shf_c4, shf_c2, shf_c1);
        }
        return;
    }

    // Combine-only path (flags == 1: L0 pre-PLE & L39 final)
    if (do_combine) {
        #pragma clang loop unroll(disable)
        for (int r = start[1]; r < end[1]; ++r) {
            const float a0 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, alpha_in));
            const float a1 = s_f32_ld_g((__global__ float*)gen_addr((int5){1, r, 0, 0, 0}, alpha_in));
            const float a2 = s_f32_ld_g((__global__ float*)gen_addr((int5){2, r, 0, 0, 0}, alpha_in));
            const float a3 = s_f32_ld_g((__global__ float*)gen_addr((int5){3, r, 0, 0, 0}, alpha_in));
            const bfloat128 ab_arr[4] = {(bfloat128)a0, (bfloat128)a1, (bfloat128)a2, (bfloat128)a3};
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 16; t += 4) {
                const int c = t << 7;
                hc_blk_buf[t + 0] = v_bf16_ld_tnsr_b((int5){c +   0, r, 0, 0, 0}, block_out);
                hc_blk_buf[t + 1] = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, block_out);
                hc_blk_buf[t + 2] = v_bf16_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, block_out);
                hc_blk_buf[t + 3] = v_bf16_ld_tnsr_b((int5){c + 384, r, 0, 0, 0}, block_out);
            }
            #pragma clang loop unroll(disable)
            for (int g = 0; g < 4; ++g) {
                const int g_col = g << 11;
                const bfloat128 ab = ab_arr[g];
                #pragma clang loop unroll(disable)
                for (int t = 0; t < 16; t += 4) {
                    const int c = g_col + (t << 7);
                    v_bf16_st_tnsr((int5){c +   0, r, 0, 0, 0}, x_res_out, v_bf16_mac_b(hc_blk_buf[t+0], ab, v_bf16_ld_tnsr_b((int5){c +   0, r, 0, 0, 0}, x_res_in)));
                    v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, x_res_out, v_bf16_mac_b(hc_blk_buf[t+1], ab, v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, x_res_in)));
                    v_bf16_st_tnsr((int5){c + 256, r, 0, 0, 0}, x_res_out, v_bf16_mac_b(hc_blk_buf[t+2], ab, v_bf16_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, x_res_in)));
                    v_bf16_st_tnsr((int5){c + 384, r, 0, 0, 0}, x_res_out, v_bf16_mac_b(hc_blk_buf[t+3], ab, v_bf16_ld_tnsr_b((int5){c + 384, r, 0, 0, 0}, x_res_in)));
                }
            }
        }
    }
}
