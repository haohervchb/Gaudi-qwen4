// SPDX-License-Identifier: Apache-2.0
// Track 2 Decode V3 Kernel: 24-TPC Hot-Expert Post-MME SwiGLU+Quant (Mode 0)
// & Descale+Scatter to `A.y_f32` (Mode 1) for Hybrid MME+TPC Batched MoE!
//
// Exact FP32 math using `convert_bfloat128_to_float128(..., SW_LINEAR)` matching linear MME output & linear `s13`/`s2`!
//
// Tensors (6 <= 16 TPC limit, dim 0 fastest):
//   Mode 0 (`hot_swiglu_quant`):
//     0  hot_hdr  I32  [8, N_hot]
//     1  gu_buf   BF16 [1024, total_rows]  (MME w13 linear output)
//     2  xs_pool  F32  [64, total_rows]
//     3  s13      F32  [1024, 256]         (linear per-channel scales)
//     4  hq_buf   F8   [512, total_rows]
//     5  hs_buf   F32  [64, total_rows]
//   Mode 1 (`hot_descale_scatter`):
//     0  hot_hdr  I32  [8, N_hot]
//     1  out_buf  BF16 [2048, total_rows]  (MME w2 linear output)
//     2  hs_buf   F32  [64, total_rows]
//     3  s2       F32  [2048, 256]         (linear per-channel scales)
//     4  y_f32    F32  [2048, S]           (direct scatter to `y_begin + j`!)
//     5  dummy    F32  [64]
// SRFs (2): S0 int n_hot, S1 int mode (0 = swiglu_quant, 1 = descale_scatter)
// Grid: dim 1 = sl in [0 .. n_hot) on 24 TPCs.
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut_w2.h"

__local__ float64 hp_wg[8];   // 2 KiB VLM: s13 gate [512] or s2 block [512]
__local__ float64 hp_wu[8];   // 2 KiB VLM: s13 up   [512]
__local__ float64 hp_h[8];    // 2 KiB VLM: SwiGLU hidden [512]

static inline minifloat256 hp_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

void main(tensor hot_hdr, tensor in_buf, tensor row_s, tensor w_s,
          tensor out_main, tensor out_s, int n_hot, int mode) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    if (mode == 0) {
        const uchar256 z_u8 = (uchar256)0u;
        const minifloat256 z_f8 = *((const minifloat256*)&z_u8);
        bfloat128 sig_tc0, sig_tc1;
        Q4_BF16_SIG6_INIT(sig_tc0, sig_tc1);
        const bfloat128 sig_k272 = (bfloat128)(bf16)272.0f;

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
                    hp_wg[k] = v_f32_ld_tnsr_b((int5){(k << 6),       eid, 0, 0, 0}, w_s, SW_L0CS);
                    hp_wu[k] = v_f32_ld_tnsr_b((int5){512 + (k << 6), eid, 0, 0, 0}, w_s, SW_L0CS);
                }

#pragma clang loop unroll(disable)
                for (int j = 0; j < n_act; ++j) {
                    const int r = row_off + j;
                    const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, row_s), 0);
                    const float128 g01 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){  0, r, 0, 0, 0}, in_buf), SW_LINEAR);
                    const float128 g23 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, in_buf), SW_LINEAR);
                    const float128 g45 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, in_buf), SW_LINEAR);
                    const float128 g67 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, in_buf), SW_LINEAR);

                    const float64 gv0 = (g01.v1 * xs) * hp_wg[0];
                    const float64 gv1 = (g01.v2 * xs) * hp_wg[1];
                    const float64 gv2 = (g23.v1 * xs) * hp_wg[2];
                    const float64 gv3 = (g23.v2 * xs) * hp_wg[3];
                    const float64 gv4 = (g45.v1 * xs) * hp_wg[4];
                    const float64 gv5 = (g45.v2 * xs) * hp_wg[5];
                    const float64 gv6 = (g67.v1 * xs) * hp_wg[6];
                    const float64 gv7 = (g67.v2 * xs) * hp_wg[7];

                    const bfloat128 gb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){gv0, gv1});
                    const bfloat128 gb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){gv2, gv3});
                    const bfloat128 gb2 = v_convert_f32_to_bf16_all_b((float64_pair_t){gv4, gv5});
                    const bfloat128 gb3 = v_convert_f32_to_bf16_all_b((float64_pair_t){gv6, gv7});
                    bfloat128 sg0, sg1, sg2, sg3;
                    Q4_BF16_SIG6_4(gb0, gb1, gb2, gb3, sig_tc0, sig_tc1, sig_k272, sg0, sg1, sg2, sg3);

                    const float64_pair_t sp0 = v_convert_bf16_to_f32_all_b(sg0);
                    const float64_pair_t sp1 = v_convert_bf16_to_f32_all_b(sg1);
                    const float64_pair_t sp2 = v_convert_bf16_to_f32_all_b(sg2);
                    const float64_pair_t sp3 = v_convert_bf16_to_f32_all_b(sg3);

                    const float128 u01 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){512, r, 0, 0, 0}, in_buf), SW_LINEAR);
                    const float128 u23 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){640, r, 0, 0, 0}, in_buf), SW_LINEAR);
                    const float128 u45 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){768, r, 0, 0, 0}, in_buf), SW_LINEAR);
                    const float128 u67 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){896, r, 0, 0, 0}, in_buf), SW_LINEAR);

                    const float64 h0 = (gv0 * sp0.v1) * ((u01.v1 * xs) * hp_wu[0]);
                    const float64 h1 = (gv1 * sp0.v2) * ((u01.v2 * xs) * hp_wu[1]);
                    const float64 h2 = (gv2 * sp1.v1) * ((u23.v1 * xs) * hp_wu[2]);
                    const float64 h3 = (gv3 * sp1.v2) * ((u23.v2 * xs) * hp_wu[3]);
                    const float64 h4 = (gv4 * sp2.v1) * ((u45.v1 * xs) * hp_wu[4]);
                    const float64 h5 = (gv5 * sp2.v2) * ((u45.v2 * xs) * hp_wu[5]);
                    const float64 h6 = (gv6 * sp3.v1) * ((u67.v1 * xs) * hp_wu[6]);
                    const float64 h7 = (gv7 * sp3.v2) * ((u67.v2 * xs) * hp_wu[7]);

                    const float64 m01 = v_f32_max_b(v_f32_abs_b(h0), v_f32_abs_b(h1));
                    const float64 m23 = v_f32_max_b(v_f32_abs_b(h2), v_f32_abs_b(h3));
                    const float64 m45 = v_f32_max_b(v_f32_abs_b(h4), v_f32_abs_b(h5));
                    const float64 m67 = v_f32_max_b(v_f32_abs_b(h6), v_f32_abs_b(h7));
                    const float64 mx  = v_f32_max_b(v_f32_max_b(m01, m23), v_f32_max_b(m45, m67));

                    const float64_pair_t sc_p = dm_linear_scale(dm_row_max(mx), 1.0e-12f);
                    const float64 inv = sc_p.v2;
                    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out_s, sc_p.v1, 0, 0);

                    const bfloat128 b0 = dm_f32_pair_to_bf16_linear(h0 * inv, h1 * inv);
                    const bfloat128 b1 = dm_f32_pair_to_bf16_linear(h2 * inv, h3 * inv);
                    const bfloat128 b2 = dm_f32_pair_to_bf16_linear(h4 * inv, h5 * inv);
                    const bfloat128 b3 = dm_f32_pair_to_bf16_linear(h6 * inv, h7 * inv);
                    v_f8_st_tnsr((int5){  0, r, 0, 0, 0}, out_main, hp_clear_neg0_f8(dm_bf16_pair_to_f8_256(b0, b1)));
                    v_f8_st_tnsr((int5){256, r, 0, 0, 0}, out_main, hp_clear_neg0_f8(dm_bf16_pair_to_f8_256(b2, b3)));
                }
            }

#pragma clang loop unroll(disable)
            for (int j = n_act; j < cap; ++j) {
                const int r = row_off + j;
                v_f8_st_tnsr((int5){  0, r, 0, 0, 0}, out_main, z_f8);
                v_f8_st_tnsr((int5){256, r, 0, 0, 0}, out_main, z_f8);
            }
        }
    } else {
        // Mode 1: Exact FP32 Descale + Direct Scatter to `A.y_f32[:, y_begin + j]`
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
                    hp_wg[k] = v_f32_ld_tnsr_b((int5){cbase + (k << 6), eid, 0, 0, 0}, w_s, SW_L0CS);
                }
#pragma clang loop unroll(disable)
                for (int j = 0; j < cnt; ++j) {
                    const int r  = row_off + j;
                    const int yr = y_begin + j;
                    const float64 hs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, row_s), 0);
                    const float128 o0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cbase +   0, r, 0, 0, 0}, in_buf), SW_LINEAR);
                    const float128 o1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cbase + 128, r, 0, 0, 0}, in_buf), SW_LINEAR);
                    const float128 o2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cbase + 256, r, 0, 0, 0}, in_buf), SW_LINEAR);
                    const float128 o3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cbase + 384, r, 0, 0, 0}, in_buf), SW_LINEAR);
                    v_f32_st_tnsr((int5){cbase +   0, yr, 0, 0, 0}, out_main, (o0.v1 * hs) * hp_wg[0]);
                    v_f32_st_tnsr((int5){cbase +  64, yr, 0, 0, 0}, out_main, (o0.v2 * hs) * hp_wg[1]);
                    v_f32_st_tnsr((int5){cbase + 128, yr, 0, 0, 0}, out_main, (o1.v1 * hs) * hp_wg[2]);
                    v_f32_st_tnsr((int5){cbase + 192, yr, 0, 0, 0}, out_main, (o1.v2 * hs) * hp_wg[3]);
                    v_f32_st_tnsr((int5){cbase + 256, yr, 0, 0, 0}, out_main, (o2.v1 * hs) * hp_wg[4]);
                    v_f32_st_tnsr((int5){cbase + 320, yr, 0, 0, 0}, out_main, (o2.v2 * hs) * hp_wg[5]);
                    v_f32_st_tnsr((int5){cbase + 384, yr, 0, 0, 0}, out_main, (o3.v1 * hs) * hp_wg[6]);
                    v_f32_st_tnsr((int5){cbase + 448, yr, 0, 0, 0}, out_main, (o3.v2 * hs) * hp_wg[7]);
                }
            }
        }
    }
}
