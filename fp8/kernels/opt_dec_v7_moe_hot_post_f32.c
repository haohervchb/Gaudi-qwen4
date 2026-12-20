// SPDX-License-Identifier: Apache-2.0
// Decode V7 Kernel: 24-TPC Exact FP32 + Block-256 Hot-Expert Post-MME SwiGLU+Quant (Mode 0)
// & Dual-Half Descale+Scatter (Mode 1) for 100%-Exact Hybrid MME+TPC Batched MoE!
//
// Matches TPC `opt_dec_v2_moe_w13_c8.c` + `opt_dec_v2_moe_w2_c8.c` to <1e-6 (0/256 & 0/1024 bit-exact!):
//   - Mode 0: reads FP32 `gu_f32 [1024, total_rows]` from `moe_w13_f8_f32_m*`, runs exact DM_SILU4_F32
//             + exact Block-256 FP8 quant -> `hq_lo [256, total_rows]`, `hq_hi [256, total_rows]`,
//             `hs_buf [64, 2*total_rows]` (rows `2*r+0 = s_lo`, `2*r+1 = s_hi`).
//   - Mode 1: reads FP32 `out_lo [2048, total_rows]` & `out_hi [2048, total_rows]` from
//             `moe_w2_f8_f32_k256_m*` + `hs_buf` + `s2` -> `(out_lo*hs_lo + out_hi*hs_hi)*s2` -> `y_f32`!
//
// Tensors (7 <= 16 TPC limit, dim 0 fastest):
//   Mode 0: 0 hot_hdr I32[8,N_hot], 1 gu_f32 F32[1024,rows], 2 xs_pool F32[64,rows], 3 s13 F32[1024,256],
//           4 hq_lo F8[256,rows], 5 hq_hi F8[256,rows], 6 hs_buf F32[64,2*rows]
//   Mode 1: 0 hot_hdr I32[8,N_hot], 1 out_lo F32[2048,rows], 2 out_hi F32[2048,rows], 3 hs_buf F32[64,2*rows],
//           4 s2 F32[2048,256], 5 y_f32 F32[2048,S], 6 dummy F32[64]
// SRFs (2): S0 int n_hot, S1 int mode (0 = swiglu_quant_b256, 1 = descale_scatter_b256)
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 hp7_wg[8];   // 2 KiB VLM: s13 gate [512] or s2 block [512]
__local__ float64 hp7_wu[8];   // 2 KiB VLM: s13 up   [512]

static inline minifloat256 hp7_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

void main(tensor hot_hdr, tensor t1, tensor t2, tensor t3,
          tensor t4, tensor t5, tensor t6, int n_hot, int mode) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    if (mode == 0) {
        const uchar256 z_u8 = (uchar256)0u;
        const minifloat256 z_f8 = *((const minifloat256*)&z_u8);

#pragma clang loop unroll(disable)
        for (int sl = start[1]; sl < end[1]; ++sl) {
            if (sl >= n_hot) break;
            const int eid     = s_i32_ld_g((__global__ int*)gen_addr((int5){0, sl, 0, 0, 0}, hot_hdr));
            const int cnt     = s_i32_ld_g((__global__ int*)gen_addr((int5){1, sl, 0, 0, 0}, hot_hdr));
            const int cap     = s_i32_ld_g((__global__ int*)gen_addr((int5){2, sl, 0, 0, 0}, hot_hdr));
            const int row_off = s_i32_ld_g((__global__ int*)gen_addr((int5){3, sl, 0, 0, 0}, hot_hdr));
            const int n_act   = (eid >= 0 && cnt > 0) ? cnt : 0;

            if (n_act > 0) {
#pragma clang loop unroll(disable)
                for (int k = 0; k < 8; ++k) {
                    hp7_wg[k] = v_f32_ld_tnsr_b((int5){(k << 6),       eid, 0, 0, 0}, t3, SW_L0CS);
                    hp7_wu[k] = v_f32_ld_tnsr_b((int5){512 + (k << 6), eid, 0, 0, 0}, t3, SW_L0CS);
                }

#pragma clang loop unroll(disable)
                for (int j = 0; j < n_act; ++j) {
                    const int r = row_off + j;
                    const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, t2), 0);

                    // Exact Block-256 Half 0 (cols 0..255) & Half 1 (cols 256..511) matching moe_w13_c8!
#pragma clang loop unroll(disable)
                    for (int hf = 0; hf < 2; ++hf) {
                        const int c0  = hf << 8;
                        const int idx = hf << 2;
                        const float64 g0 = (v_f32_ld_tnsr_b((int5){c0 +   0, r, 0, 0, 0}, t1) * xs) * hp7_wg[idx + 0];
                        const float64 g1 = (v_f32_ld_tnsr_b((int5){c0 +  64, r, 0, 0, 0}, t1) * xs) * hp7_wg[idx + 1];
                        const float64 g2 = (v_f32_ld_tnsr_b((int5){c0 + 128, r, 0, 0, 0}, t1) * xs) * hp7_wg[idx + 2];
                        const float64 g3 = (v_f32_ld_tnsr_b((int5){c0 + 192, r, 0, 0, 0}, t1) * xs) * hp7_wg[idx + 3];
                        float64 s0, s1, s2, s3;
                        DM_SILU4_F32(g0, g1, g2, g3, s0, s1, s2, s3);

                        const float64 h0 = s0 * ((v_f32_ld_tnsr_b((int5){512 + c0 +   0, r, 0, 0, 0}, t1) * xs) * hp7_wu[idx + 0]);
                        const float64 h1 = s1 * ((v_f32_ld_tnsr_b((int5){512 + c0 +  64, r, 0, 0, 0}, t1) * xs) * hp7_wu[idx + 1]);
                        const float64 h2 = s2 * ((v_f32_ld_tnsr_b((int5){512 + c0 + 128, r, 0, 0, 0}, t1) * xs) * hp7_wu[idx + 2]);
                        const float64 h3 = s3 * ((v_f32_ld_tnsr_b((int5){512 + c0 + 192, r, 0, 0, 0}, t1) * xs) * hp7_wu[idx + 3]);

                        const float64 mx = v_f32_max_b(v_f32_max_b(v_f32_abs_b(h0), v_f32_abs_b(h1)),
                                                       v_f32_max_b(v_f32_abs_b(h2), v_f32_abs_b(h3)));
                        const float64_pair_t sc_p = dm_linear_scale(dm_row_max(mx), 1.0e-12f);
                        const float64 inv = sc_p.v2;
                        v_f32_st_tnsr_partial((int5){0, (r << 1) | hf, 0, 0, 0}, t6, sc_p.v1, 0, 0);

                        const minifloat256 q = hp7_clear_neg0_f8(dm_bf16_pair_to_f8_256(
                            dm_f32_pair_to_bf16_linear(h0 * inv, h1 * inv),
                            dm_f32_pair_to_bf16_linear(h2 * inv, h3 * inv)));
                        if (hf == 0) v_f8_st_tnsr((int5){0, r, 0, 0, 0}, t4, q);
                        else         v_f8_st_tnsr((int5){0, r, 0, 0, 0}, t5, q);
                    }
                }
            }

#pragma clang loop unroll(disable)
            for (int j = n_act; j < cap; ++j) {
                const int r = row_off + j;
                v_f8_st_tnsr((int5){0, r, 0, 0, 0}, t4, z_f8);
                v_f8_st_tnsr((int5){0, r, 0, 0, 0}, t5, z_f8);
            }
        }
    } else {
        // Mode 1: Exact Block-256 FP32 Descale + Direct Scatter to `A.y_f32[:, y_begin + j]`
        (void)t6;
#pragma clang loop unroll(disable)
        for (int sl = start[1]; sl < end[1]; ++sl) {
            if (sl >= n_hot) break;
            const int eid     = s_i32_ld_g((__global__ int*)gen_addr((int5){0, sl, 0, 0, 0}, hot_hdr));
            const int cnt     = s_i32_ld_g((__global__ int*)gen_addr((int5){1, sl, 0, 0, 0}, hot_hdr));
            const int row_off = s_i32_ld_g((__global__ int*)gen_addr((int5){3, sl, 0, 0, 0}, hot_hdr));
            const int y_begin = s_i32_ld_g((__global__ int*)gen_addr((int5){5, sl, 0, 0, 0}, hot_hdr));
            if (eid < 0 || cnt <= 0) continue;

#pragma clang loop unroll(disable)
            for (int blk = 0; blk < 4; ++blk) {
                const int cbase = blk << 9;
#pragma clang loop unroll(disable)
                for (int k = 0; k < 8; ++k) {
                    hp7_wg[k] = v_f32_ld_tnsr_b((int5){cbase + (k << 6), eid, 0, 0, 0}, t4, SW_L0CS);
                }
#pragma clang loop unroll(disable)
                for (int j = 0; j < cnt; ++j) {
                    const int r  = row_off + j;
                    const int yr = y_begin + j;
                    const float64 h_lo = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, (r << 1) | 0, 0, 0, 0}, t3), 0);
                    const float64 h_hi = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, (r << 1) | 1, 0, 0, 0}, t3), 0);
#pragma clang loop unroll(disable)
                    for (int k = 0; k < 8; ++k) {
                        const int c = cbase + (k << 6);
                        const float64 lo = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t1);
                        const float64 hi = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t2);
                        v_f32_st_tnsr((int5){c, yr, 0, 0, 0}, t5, v_f32_mac_b(hi, h_hi, lo * h_lo) * hp7_wg[k]);
                    }
                }
            }
        }
    }
}
