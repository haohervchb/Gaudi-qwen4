// SPDX-License-Identifier: Apache-2.0
// Decode V8 Kernel: 24-TPC 2-Bank Overlapped FP8 Descale + 6-Op VRF-LUT SwiGLU (`Q4_BF16_SIG6_4`) + FP8 Quant!
//
// Runs 100% OVERLAPPED on TPC behind the opposite MME bank (`W13(B)` or `W2(B)`).
// Uses `SW_L0CS` streaming cache bypass on `w13_s` (when chunk_shift == 0) and 6-op `Q4_BF16_SIG6_4` on MoE SwiGLU!
//
// Tensors (6):
//   0  bin_meta  I32  [2 + cap, 256]        (PCIe host RAM: row b = [eid, take, ...])
//   1  gu_buf    BF16 [1024, K_bank * cap]  (SRAM bank A/B MME W13 output)
//   2  xs_ga     F32  [64,   K_bank * cap]  (SRAM bank A/B input scales)
//   3  w13_s     F32  [1024, 256]           (HBM linear per-channel scales)
//   4  hq_buf    F8   [512,  K_bank * cap]  (SRAM bank A/B, aliases x_ga!)
//   5  hs_all    F32  [64,   1024]          (SRAM flat A.rec_mid, written at out_row_base + local_row!)
// SRFs (4): S0 int bin_off, S1 int out_row_base, S2 int cap, S3 int chunk_shift (0 for cap<=8; 1/2/3 for 16/32/64)
// Grid: dim 1 = item in [0 .. K_bank << chunk_shift) on 24 TPCs (at most 8 rows per work item!).
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut_w2.h"

__local__ float64 sw8_wg[8];   // 2 KiB VLM: s13 gate [512]
__local__ float64 sw8_wu[8];   // 2 KiB VLM: s13 up   [512]

static inline minifloat256 sw8_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

void main(tensor bin_meta, tensor gu_buf, tensor xs_ga, tensor w13_s,
          tensor hq_buf, tensor hs_all,
          int bin_off, int out_row_base, int cap, int chunk_shift) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    bfloat128 sig_tc0, sig_tc1;
    Q4_BF16_SIG6_INIT(sig_tc0, sig_tc1);
    const bfloat128 sig_k272 = (bfloat128)(bf16)272.0f;

    const uchar256 z_u8 = (uchar256)0u;
    const minifloat256 z_f8 = *((const minifloat256*)&z_u8);
    const int ch_mask = (1 << chunk_shift) - 1;
    const int r_step  = (chunk_shift == 0) ? cap : 8;

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int j     = item >> chunk_shift;
        const int ch    = item & ch_mask;
        const int b     = bin_off + j;
        const int eid   = s_i32_ld_g((__global__ int*)gen_addr((int5){0, b, 0, 0, 0}, bin_meta));
        const int take  = s_i32_ld_g((__global__ int*)gen_addr((int5){1, b, 0, 0, 0}, bin_meta));
        const int r_beg = ch << 3;
        const int r_end = r_beg + r_step;
        const int r_act = (take < r_end) ? take : r_end;
        const int j_off = j * cap;

        if (eid >= 0 && r_beg < r_act) {
            if (chunk_shift == 0) {
#pragma clang loop unroll(disable)
                for (int k = 0; k < 8; ++k) {
                    sw8_wg[k] = v_f32_ld_tnsr_b((int5){(k << 6),       eid, 0, 0, 0}, w13_s, SW_L0CS);
                    sw8_wu[k] = v_f32_ld_tnsr_b((int5){512 + (k << 6), eid, 0, 0, 0}, w13_s, SW_L0CS);
                }
            } else {
#pragma clang loop unroll(disable)
                for (int k = 0; k < 8; ++k) {
                    sw8_wg[k] = v_f32_ld_tnsr_b((int5){(k << 6),       eid, 0, 0, 0}, w13_s);
                    sw8_wu[k] = v_f32_ld_tnsr_b((int5){512 + (k << 6), eid, 0, 0, 0}, w13_s);
                }
            }

#pragma clang loop unroll(disable)
            for (int rr = r_beg; rr < r_act; ++rr) {
                const int lr = j_off + rr;
                const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, lr, 0, 0, 0}, xs_ga), 0);

                // Load ALL 512 gate + 512 up channels in 8 BF16 vector loads
                const float128 g01 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){  0, lr, 0, 0, 0}, gu_buf), SW_LINEAR);
                const float128 g23 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){128, lr, 0, 0, 0}, gu_buf), SW_LINEAR);
                const float128 g45 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){256, lr, 0, 0, 0}, gu_buf), SW_LINEAR);
                const float128 g67 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){384, lr, 0, 0, 0}, gu_buf), SW_LINEAR);

                const float64 gv0 = (g01.v1 * xs) * sw8_wg[0];
                const float64 gv1 = (g01.v2 * xs) * sw8_wg[1];
                const float64 gv2 = (g23.v1 * xs) * sw8_wg[2];
                const float64 gv3 = (g23.v2 * xs) * sw8_wg[3];
                const float64 gv4 = (g45.v1 * xs) * sw8_wg[4];
                const float64 gv5 = (g45.v2 * xs) * sw8_wg[5];
                const float64 gv6 = (g67.v1 * xs) * sw8_wg[6];
                const float64 gv7 = (g67.v2 * xs) * sw8_wg[7];

                // 6-op VRF-shuffle sigmoid across ALL 512 channels simultaneously (24 VPU ops, 0 stalls!)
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

                const float128 u01 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){512, lr, 0, 0, 0}, gu_buf), SW_LINEAR);
                const float128 u23 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){640, lr, 0, 0, 0}, gu_buf), SW_LINEAR);
                const float128 u45 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){768, lr, 0, 0, 0}, gu_buf), SW_LINEAR);
                const float128 u67 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){896, lr, 0, 0, 0}, gu_buf), SW_LINEAR);

                const float64 h0 = (gv0 * sp0.v1) * ((u01.v1 * xs) * sw8_wu[0]);
                const float64 h1 = (gv1 * sp0.v2) * ((u01.v2 * xs) * sw8_wu[1]);
                const float64 h2 = (gv2 * sp1.v1) * ((u23.v1 * xs) * sw8_wu[2]);
                const float64 h3 = (gv3 * sp1.v2) * ((u23.v2 * xs) * sw8_wu[3]);
                const float64 h4 = (gv4 * sp2.v1) * ((u45.v1 * xs) * sw8_wu[4]);
                const float64 h5 = (gv5 * sp2.v2) * ((u45.v2 * xs) * sw8_wu[5]);
                const float64 h6 = (gv6 * sp3.v1) * ((u67.v1 * xs) * sw8_wu[6]);
                const float64 h7 = (gv7 * sp3.v2) * ((u67.v2 * xs) * sw8_wu[7]);

                const float64 m01 = v_f32_max_b(v_f32_abs_b(h0), v_f32_abs_b(h1));
                const float64 m23 = v_f32_max_b(v_f32_abs_b(h2), v_f32_abs_b(h3));
                const float64 m45 = v_f32_max_b(v_f32_abs_b(h4), v_f32_abs_b(h5));
                const float64 m67 = v_f32_max_b(v_f32_abs_b(h6), v_f32_abs_b(h7));
                const float64 mx  = v_f32_max_b(v_f32_max_b(m01, m23), v_f32_max_b(m45, m67));

                const float64_pair_t sc_p = dm_linear_scale(dm_row_max(mx), 1.0e-12f);
                const float64 inv = sc_p.v2;
                v_f32_st_tnsr_partial((int5){0, out_row_base + lr, 0, 0, 0}, hs_all, sc_p.v1, 0, 0);

                const bfloat128 b0 = dm_f32_pair_to_bf16_linear(h0 * inv, h1 * inv);
                const bfloat128 b1 = dm_f32_pair_to_bf16_linear(h2 * inv, h3 * inv);
                const bfloat128 b2 = dm_f32_pair_to_bf16_linear(h4 * inv, h5 * inv);
                const bfloat128 b3 = dm_f32_pair_to_bf16_linear(h6 * inv, h7 * inv);
                v_f8_st_tnsr((int5){  0, lr, 0, 0, 0}, hq_buf, sw8_clear_neg0_f8(dm_bf16_pair_to_f8_256(b0, b1)));
                v_f8_st_tnsr((int5){256, lr, 0, 0, 0}, hq_buf, sw8_clear_neg0_f8(dm_bf16_pair_to_f8_256(b2, b3)));
            }
        }

        const int pad_beg = (r_act > r_beg) ? r_act : r_beg;
#pragma clang loop unroll(disable)
        for (int rr = pad_beg; rr < r_end; ++rr) {
            const int lr = j_off + rr;
            v_f8_st_tnsr((int5){  0, lr, 0, 0, 0}, hq_buf, z_f8);
            v_f8_st_tnsr((int5){256, lr, 0, 0, 0}, hq_buf, z_f8);
        }
    }
}
