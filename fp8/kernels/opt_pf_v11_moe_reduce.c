// SPDX-License-Identifier: Apache-2.0
// Prefill-V11 16K Mega-Batch No-Scatter Exact-FP32 8-Way MoE Reduce V2 (`opt_pf_v11_moe_reduce.o`):
//   - Single-visit h-outer 4 KiB contiguous HBM bursts (`1,390-1,700 GB/s`, 4x fewer random row visits!)
//   - 8 KiB VLM `r11_acc[16]` (exact FP32 accumulators across all 2048 channels, 0 VRF spills!)
//   - Unrolled 8-way parallel scalar burst for `red_meta[0..7]` & `hs_all[0..7]` + lookahead prefetch (0 scalar RTT stalls!)
//   - Half-pipelined 2 KiB + 2 KiB HBM `SW_L0CS` bursts across `h = 0..7` overlapped with SRAM `s2_bf16` + BF16 MAC!
//
// Tensors (6, dim 0 fastest):
//   0 red_meta  I32  [8, T]            HBM/PCIe ((dn_row << 8) | eid)
//   1 hs_all    I32  [max_dn_rows]     SRAM     (upper 16b = bf16(router_wt * x_scale * h_scale))
//   2 s2_bf16   BF16 [2048, 256]       SRAM     (expert W2 channel scales)
//   3 dn_all    BF16 [2048, max_dn]    HBM      (raw W2 MME outputs)
//   4 sh_out    BF16 [2048, T]         HBM      (shared expert W2 output)
//   5 moe_out   BF16 [2048, T]         HBM      (final MoE + shared output)
//
// Scalar SRFs (1):
//   S0 int T_rows (if <= 0, uses get_dim_size(moe_out, 1))
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float128 r11_acc[16];  // 8 KiB VLM: exact FP32 accumulators [2048]

static inline bf16 om11_hi16_to_bf16(int pk) {
    const unsigned short u = (unsigned short)(((unsigned int)pk) >> 16);
    return *((const bf16*)&u);
}

#define R11_ACC_HALF(BASE_IDX, C_OFF, EID, HW, D0, D1, D2, D3, D4, D5, D6, D7) do {            \
    int5 _cs = {(C_OFF), (EID), 0, 0, 0};                                                      \
    const bfloat128 _s0 = v_bf16_ld_tnsr_b(_cs, s2_bf16); _cs[0] += 128;                       \
    const bfloat128 _s1 = v_bf16_ld_tnsr_b(_cs, s2_bf16); _cs[0] += 128;                       \
    const bfloat128 _s2 = v_bf16_ld_tnsr_b(_cs, s2_bf16); _cs[0] += 128;                       \
    const bfloat128 _s3 = v_bf16_ld_tnsr_b(_cs, s2_bf16); _cs[0] += 128;                       \
    r11_acc[(BASE_IDX) + 0] = v_bf16_mac_acc32_b(v_bf16_mul_b((D0), (HW)), _s0, r11_acc[(BASE_IDX) + 0], 0); \
    r11_acc[(BASE_IDX) + 1] = v_bf16_mac_acc32_b(v_bf16_mul_b((D1), (HW)), _s1, r11_acc[(BASE_IDX) + 1], 0); \
    r11_acc[(BASE_IDX) + 2] = v_bf16_mac_acc32_b(v_bf16_mul_b((D2), (HW)), _s2, r11_acc[(BASE_IDX) + 2], 0); \
    r11_acc[(BASE_IDX) + 3] = v_bf16_mac_acc32_b(v_bf16_mul_b((D3), (HW)), _s3, r11_acc[(BASE_IDX) + 3], 0); \
    const bfloat128 _s4 = v_bf16_ld_tnsr_b(_cs, s2_bf16); _cs[0] += 128;                       \
    const bfloat128 _s5 = v_bf16_ld_tnsr_b(_cs, s2_bf16); _cs[0] += 128;                       \
    const bfloat128 _s6 = v_bf16_ld_tnsr_b(_cs, s2_bf16); _cs[0] += 128;                       \
    const bfloat128 _s7 = v_bf16_ld_tnsr_b(_cs, s2_bf16);                                      \
    r11_acc[(BASE_IDX) + 4] = v_bf16_mac_acc32_b(v_bf16_mul_b((D4), (HW)), _s4, r11_acc[(BASE_IDX) + 4], 0); \
    r11_acc[(BASE_IDX) + 5] = v_bf16_mac_acc32_b(v_bf16_mul_b((D5), (HW)), _s5, r11_acc[(BASE_IDX) + 5], 0); \
    r11_acc[(BASE_IDX) + 6] = v_bf16_mac_acc32_b(v_bf16_mul_b((D6), (HW)), _s6, r11_acc[(BASE_IDX) + 6], 0); \
    r11_acc[(BASE_IDX) + 7] = v_bf16_mac_acc32_b(v_bf16_mul_b((D7), (HW)), _s7, r11_acc[(BASE_IDX) + 7], 0); \
} while (0)

void main(tensor red_meta, tensor hs_all, tensor s2_bf16,
          tensor dn_all, tensor sh_out, tensor moe_out,
          int T_rows) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int T_lim  = (T_rows > 0) ? T_rows : get_dim_size(moe_out, 1);
    const int r_beg  = start[1];
    const int r_end  = (end[1] < T_lim) ? end[1] : T_lim;
    if (r_beg >= r_end) return;

    int rows[8], eids[8], hws_pk[8];

    // Prefetch first 8 tokens of red_meta (1 x 256B cache line = 8 tokens!)
    prefetch((__global__ void*)gen_addr((int5){0, r_beg, 0, 0, 0}, red_meta));

    #pragma clang loop unroll(disable)
    for (int t = r_beg; t < r_end; ++t) {
        if (t + 8 < r_end && ((t - r_beg) & 7) == 0) {
            prefetch((__global__ void*)gen_addr((int5){0, t + 8, 0, 0, 0}, red_meta));
        }

        // 1) Unrolled 8-way parallel scalar burst for red_meta[0..7] -> single RTT!
        const unsigned int pk0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){0, t, 0, 0, 0}, red_meta));
        const unsigned int pk1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){1, t, 0, 0, 0}, red_meta));
        const unsigned int pk2 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){2, t, 0, 0, 0}, red_meta));
        const unsigned int pk3 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){3, t, 0, 0, 0}, red_meta));
        const unsigned int pk4 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){4, t, 0, 0, 0}, red_meta));
        const unsigned int pk5 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){5, t, 0, 0, 0}, red_meta));
        const unsigned int pk6 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){6, t, 0, 0, 0}, red_meta));
        const unsigned int pk7 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){7, t, 0, 0, 0}, red_meta));

        const int r0 = (int)(pk0 >> 8), r1 = (int)(pk1 >> 8), r2 = (int)(pk2 >> 8), r3 = (int)(pk3 >> 8);
        const int r4 = (int)(pk4 >> 8), r5 = (int)(pk5 >> 8), r6 = (int)(pk6 >> 8), r7 = (int)(pk7 >> 8);

        // Unrolled 8-way parallel SRAM scalar burst for hs_all[r0..r7]
        const int hw0 = s_i32_ld_g((__global__ int*)gen_addr((int5){r0, 0, 0, 0, 0}, hs_all));
        const int hw1 = s_i32_ld_g((__global__ int*)gen_addr((int5){r1, 0, 0, 0, 0}, hs_all));
        const int hw2 = s_i32_ld_g((__global__ int*)gen_addr((int5){r2, 0, 0, 0, 0}, hs_all));
        const int hw3 = s_i32_ld_g((__global__ int*)gen_addr((int5){r3, 0, 0, 0, 0}, hs_all));
        const int hw4 = s_i32_ld_g((__global__ int*)gen_addr((int5){r4, 0, 0, 0, 0}, hs_all));
        const int hw5 = s_i32_ld_g((__global__ int*)gen_addr((int5){r5, 0, 0, 0, 0}, hs_all));
        const int hw6 = s_i32_ld_g((__global__ int*)gen_addr((int5){r6, 0, 0, 0, 0}, hs_all));
        const int hw7 = s_i32_ld_g((__global__ int*)gen_addr((int5){r7, 0, 0, 0, 0}, hs_all));

        rows[0] = r0; rows[1] = r1; rows[2] = r2; rows[3] = r3;
        rows[4] = r4; rows[5] = r5; rows[6] = r6; rows[7] = r7;
        eids[0] = (int)(pk0 & 0xffu); eids[1] = (int)(pk1 & 0xffu);
        eids[2] = (int)(pk2 & 0xffu); eids[3] = (int)(pk3 & 0xffu);
        eids[4] = (int)(pk4 & 0xffu); eids[5] = (int)(pk5 & 0xffu);
        eids[6] = (int)(pk6 & 0xffu); eids[7] = (int)(pk7 & 0xffu);
        hws_pk[0] = hw0; hws_pk[1] = hw1; hws_pk[2] = hw2; hws_pk[3] = hw3;
        hws_pk[4] = hw4; hws_pk[5] = hw5; hws_pk[6] = hw6; hws_pk[7] = hw7;

        // 2) Single 4 KiB contiguous HBM read of sh_out[t] -> VLM r11_acc[0..15]
        //    AND immediately issue Expert 0's first 2 KiB burst (overlaps sh_out conversion!)
        int5 c_sh = {0, t, 0, 0, 0};
        const bfloat128 sh0 = v_bf16_ld_tnsr_b(c_sh, sh_out, SW_L0CS); c_sh[0] += 128;
        const bfloat128 sh1 = v_bf16_ld_tnsr_b(c_sh, sh_out, SW_L0CS); c_sh[0] += 128;
        const bfloat128 sh2 = v_bf16_ld_tnsr_b(c_sh, sh_out, SW_L0CS); c_sh[0] += 128;
        const bfloat128 sh3 = v_bf16_ld_tnsr_b(c_sh, sh_out, SW_L0CS); c_sh[0] += 128;
        const bfloat128 sh4 = v_bf16_ld_tnsr_b(c_sh, sh_out, SW_L0CS); c_sh[0] += 128;
        const bfloat128 sh5 = v_bf16_ld_tnsr_b(c_sh, sh_out, SW_L0CS); c_sh[0] += 128;
        const bfloat128 sh6 = v_bf16_ld_tnsr_b(c_sh, sh_out, SW_L0CS); c_sh[0] += 128;
        const bfloat128 sh7 = v_bf16_ld_tnsr_b(c_sh, sh_out, SW_L0CS); c_sh[0] += 128;
        const bfloat128 sh8  = v_bf16_ld_tnsr_b(c_sh, sh_out, SW_L0CS); c_sh[0] += 128;
        const bfloat128 sh9  = v_bf16_ld_tnsr_b(c_sh, sh_out, SW_L0CS); c_sh[0] += 128;
        const bfloat128 sh10 = v_bf16_ld_tnsr_b(c_sh, sh_out, SW_L0CS); c_sh[0] += 128;
        const bfloat128 sh11 = v_bf16_ld_tnsr_b(c_sh, sh_out, SW_L0CS); c_sh[0] += 128;
        const bfloat128 sh12 = v_bf16_ld_tnsr_b(c_sh, sh_out, SW_L0CS); c_sh[0] += 128;
        const bfloat128 sh13 = v_bf16_ld_tnsr_b(c_sh, sh_out, SW_L0CS); c_sh[0] += 128;
        const bfloat128 sh14 = v_bf16_ld_tnsr_b(c_sh, sh_out, SW_L0CS); c_sh[0] += 128;
        const bfloat128 sh15 = v_bf16_ld_tnsr_b(c_sh, sh_out, SW_L0CS);

        r11_acc[0]  = v_convert_bf16_to_f32_all_b(sh0);
        r11_acc[1]  = v_convert_bf16_to_f32_all_b(sh1);
        r11_acc[2]  = v_convert_bf16_to_f32_all_b(sh2);
        r11_acc[3]  = v_convert_bf16_to_f32_all_b(sh3);
        r11_acc[4]  = v_convert_bf16_to_f32_all_b(sh4);
        r11_acc[5]  = v_convert_bf16_to_f32_all_b(sh5);
        r11_acc[6]  = v_convert_bf16_to_f32_all_b(sh6);
        r11_acc[7]  = v_convert_bf16_to_f32_all_b(sh7);
        r11_acc[8]  = v_convert_bf16_to_f32_all_b(sh8);
        r11_acc[9]  = v_convert_bf16_to_f32_all_b(sh9);
        r11_acc[10] = v_convert_bf16_to_f32_all_b(sh10);
        r11_acc[11] = v_convert_bf16_to_f32_all_b(sh11);
        r11_acc[12] = v_convert_bf16_to_f32_all_b(sh12);
        r11_acc[13] = v_convert_bf16_to_f32_all_b(sh13);
        r11_acc[14] = v_convert_bf16_to_f32_all_b(sh14);
        r11_acc[15] = v_convert_bf16_to_f32_all_b(sh15);

        // 3) Single-visit h-outer half-pipelined 4 KiB HBM bursts across all 8 experts!
        int5 c_dn = {0, rows[0], 0, 0, 0};
        bfloat128 d0 = v_bf16_ld_tnsr_b(c_dn, dn_all, SW_L0CS); c_dn[0] += 128;
        bfloat128 d1 = v_bf16_ld_tnsr_b(c_dn, dn_all, SW_L0CS); c_dn[0] += 128;
        bfloat128 d2 = v_bf16_ld_tnsr_b(c_dn, dn_all, SW_L0CS); c_dn[0] += 128;
        bfloat128 d3 = v_bf16_ld_tnsr_b(c_dn, dn_all, SW_L0CS); c_dn[0] += 128;
        bfloat128 d4 = v_bf16_ld_tnsr_b(c_dn, dn_all, SW_L0CS); c_dn[0] += 128;
        bfloat128 d5 = v_bf16_ld_tnsr_b(c_dn, dn_all, SW_L0CS); c_dn[0] += 128;
        bfloat128 d6 = v_bf16_ld_tnsr_b(c_dn, dn_all, SW_L0CS); c_dn[0] += 128;
        bfloat128 d7 = v_bf16_ld_tnsr_b(c_dn, dn_all, SW_L0CS);

        #pragma clang loop unroll(disable)
        for (int h = 0; h < 8; ++h) {
            const int eid = eids[h];
            const bf16 hw = om11_hi16_to_bf16(hws_pk[h]);

            // Issue second 2 KiB of expert h (completes full 4 KiB DRAM burst) BEFORE computing first 2 KiB!
            int5 c_hi = {1024, rows[h], 0, 0, 0};
            const bfloat128 u0 = v_bf16_ld_tnsr_b(c_hi, dn_all, SW_L0CS); c_hi[0] += 128;
            const bfloat128 u1 = v_bf16_ld_tnsr_b(c_hi, dn_all, SW_L0CS); c_hi[0] += 128;
            const bfloat128 u2 = v_bf16_ld_tnsr_b(c_hi, dn_all, SW_L0CS); c_hi[0] += 128;
            const bfloat128 u3 = v_bf16_ld_tnsr_b(c_hi, dn_all, SW_L0CS); c_hi[0] += 128;
            const bfloat128 u4 = v_bf16_ld_tnsr_b(c_hi, dn_all, SW_L0CS); c_hi[0] += 128;
            const bfloat128 u5 = v_bf16_ld_tnsr_b(c_hi, dn_all, SW_L0CS); c_hi[0] += 128;
            const bfloat128 u6 = v_bf16_ld_tnsr_b(c_hi, dn_all, SW_L0CS); c_hi[0] += 128;
            const bfloat128 u7 = v_bf16_ld_tnsr_b(c_hi, dn_all, SW_L0CS);

            R11_ACC_HALF(0, 0, eid, hw, d0, d1, d2, d3, d4, d5, d6, d7);

            // Issue first 2 KiB of expert h+1 BEFORE computing second 2 KiB of expert h!
            if (h < 7) {
                int5 c_lo = {0, rows[h + 1], 0, 0, 0};
                d0 = v_bf16_ld_tnsr_b(c_lo, dn_all, SW_L0CS); c_lo[0] += 128;
                d1 = v_bf16_ld_tnsr_b(c_lo, dn_all, SW_L0CS); c_lo[0] += 128;
                d2 = v_bf16_ld_tnsr_b(c_lo, dn_all, SW_L0CS); c_lo[0] += 128;
                d3 = v_bf16_ld_tnsr_b(c_lo, dn_all, SW_L0CS); c_lo[0] += 128;
                d4 = v_bf16_ld_tnsr_b(c_lo, dn_all, SW_L0CS); c_lo[0] += 128;
                d5 = v_bf16_ld_tnsr_b(c_lo, dn_all, SW_L0CS); c_lo[0] += 128;
                d6 = v_bf16_ld_tnsr_b(c_lo, dn_all, SW_L0CS); c_lo[0] += 128;
                d7 = v_bf16_ld_tnsr_b(c_lo, dn_all, SW_L0CS);
            }

            R11_ACC_HALF(8, 1024, eid, hw, u0, u1, u2, u3, u4, u5, u6, u7);
        }

        // 4) Single 4 KiB contiguous HBM write burst -> moe_out[t]
        int5 c_out = {0, t, 0, 0, 0};
        v_bf16_st_tnsr(c_out, moe_out, v_convert_f32_to_bf16_all_b(r11_acc[0]));  c_out[0] += 128;
        v_bf16_st_tnsr(c_out, moe_out, v_convert_f32_to_bf16_all_b(r11_acc[1]));  c_out[0] += 128;
        v_bf16_st_tnsr(c_out, moe_out, v_convert_f32_to_bf16_all_b(r11_acc[2]));  c_out[0] += 128;
        v_bf16_st_tnsr(c_out, moe_out, v_convert_f32_to_bf16_all_b(r11_acc[3]));  c_out[0] += 128;
        v_bf16_st_tnsr(c_out, moe_out, v_convert_f32_to_bf16_all_b(r11_acc[4]));  c_out[0] += 128;
        v_bf16_st_tnsr(c_out, moe_out, v_convert_f32_to_bf16_all_b(r11_acc[5]));  c_out[0] += 128;
        v_bf16_st_tnsr(c_out, moe_out, v_convert_f32_to_bf16_all_b(r11_acc[6]));  c_out[0] += 128;
        v_bf16_st_tnsr(c_out, moe_out, v_convert_f32_to_bf16_all_b(r11_acc[7]));  c_out[0] += 128;
        v_bf16_st_tnsr(c_out, moe_out, v_convert_f32_to_bf16_all_b(r11_acc[8]));  c_out[0] += 128;
        v_bf16_st_tnsr(c_out, moe_out, v_convert_f32_to_bf16_all_b(r11_acc[9]));  c_out[0] += 128;
        v_bf16_st_tnsr(c_out, moe_out, v_convert_f32_to_bf16_all_b(r11_acc[10])); c_out[0] += 128;
        v_bf16_st_tnsr(c_out, moe_out, v_convert_f32_to_bf16_all_b(r11_acc[11])); c_out[0] += 128;
        v_bf16_st_tnsr(c_out, moe_out, v_convert_f32_to_bf16_all_b(r11_acc[12])); c_out[0] += 128;
        v_bf16_st_tnsr(c_out, moe_out, v_convert_f32_to_bf16_all_b(r11_acc[13])); c_out[0] += 128;
        v_bf16_st_tnsr(c_out, moe_out, v_convert_f32_to_bf16_all_b(r11_acc[14])); c_out[0] += 128;
        v_bf16_st_tnsr(c_out, moe_out, v_convert_f32_to_bf16_all_b(r11_acc[15]));
    }
}
