// SPDX-License-Identifier: Apache-2.0
// Decode V8 Ultra-Fast HC Low-Rank SiLU(x * 0.25) + Optional FP8 Quant (`Q4_BF16_SIG_INIT` 8-op LUT!):
//   100% ABI-compatible with `qwen4_hc_silu_div4.o` for D == 256 (HC_LOWRANK = 256).
//   Replaces slow `DM_SILU4_F32` with 8-op VRF-shuffle BF16 sigmoid (`q4_bf16_sig1`), `.text < 6 KiB`!
//
// Tensors (6, dim 0 fastest):
//   0 down_out   BF16 [256, T]
//   1 row_s      F32  [1, T]
//   2 col_s_int  F32  [256]
//   3 out_bf16   BF16 [256, T]
//   4 out_f8     F8   [256, T]
//   5 out_s      F32  [1, T]
// SRFs (2): S0 float scale_mult (0.25f), S1 int flags (bit0=do_descale, bit1=do_quant, bit2=skip_bf16)
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut.h"

static inline minifloat256 v8hcs_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

void main(tensor down_out, tensor row_s, tensor col_s_int,
          tensor out_bf16, tensor out_f8, tensor out_s,
          float scale_mult, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int do_descale = flags & 1;
    const int do_quant   = (flags >> 1) & 1;
    const int write_bf16 = ((flags >> 2) & 1) == 0;

    bfloat128 sig_tc0, sig_tc1;
    Q4_BF16_SIG_INIT(sig_tc0, sig_tc1);
    const bfloat128 sig_k256 = (bfloat128)(bf16)256.0f;

    float64 cs0 = 1.0f, cs1 = 1.0f, cs2 = 1.0f, cs3 = 1.0f;
    if (do_descale) {
        cs0 = v_f32_ld_tnsr_b((int5){0,   0, 0, 0, 0}, col_s_int);
        cs1 = v_f32_ld_tnsr_b((int5){64,  0, 0, 0, 0}, col_s_int);
        cs2 = v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, col_s_int);
        cs3 = v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, col_s_int);
    }

#pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; ++r) {
        const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, down_out));
        const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, down_out));

        float64 z0, z1, z2, z3;
        if (do_descale) {
            const float64 sa = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, row_s), 0) * scale_mult;
            z0 = p0.v1 * (cs0 * sa);
            z1 = p0.v2 * (cs1 * sa);
            z2 = p1.v1 * (cs2 * sa);
            z3 = p1.v2 * (cs3 * sa);
        } else {
            z0 = p0.v1 * scale_mult;
            z1 = p0.v2 * scale_mult;
            z2 = p1.v1 * scale_mult;
            z3 = p1.v2 * scale_mult;
        }

        const bfloat128 zb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){z0, z1});
        const bfloat128 zb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){z2, z3});
        const float64_pair_t s0 = v_convert_bf16_to_f32_all_b(q4_bf16_sig1(zb0, sig_tc0, sig_tc1, sig_k256, (bf16)0.5f));
        const float64_pair_t s1 = v_convert_bf16_to_f32_all_b(q4_bf16_sig1(zb1, sig_tc0, sig_tc1, sig_k256, (bf16)0.5f));

        const bfloat128 b0 = v_convert_f32_to_bf16_all_b((float64_pair_t){z0 * s0.v1, z1 * s0.v2});
        const bfloat128 b1 = v_convert_f32_to_bf16_all_b((float64_pair_t){z2 * s1.v1, z3 * s1.v2});

        if (write_bf16) {
            v_bf16_st_tnsr((int5){0,   r, 0, 0, 0}, out_bf16, b0);
            v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, out_bf16, b1);
        }
        if (do_quant) {
            const float64_pair_t q0 = v_convert_bf16_to_f32_all_b(b0);
            const float64_pair_t q1 = v_convert_bf16_to_f32_all_b(b1);
            const float64 mx = v_f32_max_b(
                v_f32_max_b(v_f32_abs_b(q0.v1), v_f32_abs_b(q0.v2)),
                v_f32_max_b(v_f32_abs_b(q1.v1), v_f32_abs_b(q1.v2)));
            const float64_pair_t sc_p = dm_linear_scale(dm_row_max(mx), 1.0e-12f);
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out_s, sc_p.v1, 0, 0);
            const float64 inv = sc_p.v2;
            const minifloat256 q = v8hcs_clear_neg0_f8(dm_f32_interleaved_to_f8_256(
                q0.v1 * inv, q0.v2 * inv, q1.v1 * inv, q1.v2 * inv));
            v_f8_st_tnsr((int5){0, r, 0, 0, 0}, out_f8, q);
        }
    }
}
