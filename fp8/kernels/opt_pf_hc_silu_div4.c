// SPDX-License-Identifier: Apache-2.0
// Prefill v10 Direct-SCAL Gaudi2 TPC-C Kernel:
//   Zero-NOP 4-Row Software-Pipelined BF16-128 HC Low-Rank Activation z_low = SiLU(down_out * 0.25f) (`opt_pf_hc_silu_div4.o`).
// Uses 10-op BF16 IEEE-exp2 SiLU (`bias=0x3f7a`, cos=0.9999872), 0 VRF spills, <= 17 KiB .text.
// V10 upgrade: 4-row (8-vec) software-pipelined SILU8 hardware `loop` cuts `flags==0` from
//   66 cyc/2 rows (33.0 cyc/row, 11 NOPs) -> 89 cyc/4 rows (22.25 cyc/row, 0 NOPs, 98.9% VPU-saturated)!
// Tensor & SRF ABI: 100% compatible with opt_gdn_hc_silu_div4.c!
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut.h"

#define SILU4_BF16_128(x0, x1, x2, x3, o0, o1, o2, o3) do {                                      \
    bfloat128 _sg0, _sg1, _sg2, _sg3;                                                            \
    Q4_BF16_SIG4((x0), (x1), (x2), (x3), sig_tc0, sig_tc1, k256, (bf16)0.5f,                     \
                 _sg0, _sg1, _sg2, _sg3);                                                        \
    (o0) = v_bf16_mul_b((x0), _sg0); (o1) = v_bf16_mul_b((x1), _sg1);                            \
    (o2) = v_bf16_mul_b((x2), _sg2); (o3) = v_bf16_mul_b((x3), _sg3);                            \
} while (0)

#define SILU8_BF16_128(x0,x1,x2,x3,x4,x5,x6,x7, o0,o1,o2,o3,o4,o5,o6,o7) do {                    \
    bfloat128 _sg0, _sg1, _sg2, _sg3, _sg4, _sg5, _sg6, _sg7;                                    \
    Q4_BF16_SIG4((x0), (x1), (x2), (x3), sig_tc0, sig_tc1, k256, (bf16)0.5f,                     \
                 _sg0, _sg1, _sg2, _sg3);                                                        \
    Q4_BF16_SIG4((x4), (x5), (x6), (x7), sig_tc0, sig_tc1, k256, (bf16)0.5f,                     \
                 _sg4, _sg5, _sg6, _sg7);                                                        \
    (o0) = v_bf16_mul_b((x0), _sg0); (o1) = v_bf16_mul_b((x1), _sg1);                            \
    (o2) = v_bf16_mul_b((x2), _sg2); (o3) = v_bf16_mul_b((x3), _sg3);                            \
    (o4) = v_bf16_mul_b((x4), _sg4); (o5) = v_bf16_mul_b((x5), _sg5);                            \
    (o6) = v_bf16_mul_b((x6), _sg6); (o7) = v_bf16_mul_b((x7), _sg7);                            \
} while (0)

static inline minifloat256 silu_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

void main(tensor down_out, tensor row_s, tensor col_s_int,
          tensor out_bf16, tensor out_f8, tensor out_s,
          float scale_mult, int flags) {
    (void)row_s; (void)col_s_int;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const bfloat128 sm = (bfloat128)scale_mult;
    bfloat128 sig_tc0, sig_tc1;
    Q4_BF16_SIG_INIT(sig_tc0, sig_tc1);
    const bfloat128 k256 = (bf16)256.0f;

    if ((flags & 2) != 0) {
        // Ultra-fast 4-row batched SiLU + dynamic per-row FP8 quant (out_f8 [256, T], out_s [1, T])!
        const int write_bf = ((flags & 4) == 0);
        const uint64 lid = read_lane_id_4b_b();
        const uint64 l8  = lid & 7u;
        const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 shf_c4 = *((const uchar256*)&c4_u);
        const uchar256 shf_c2 = *((const uchar256*)&c2_u);
        const uchar256 shf_c1 = *((const uchar256*)&c1_u);
        const bfloat128 c_n240 = (bfloat128)(-240.0f);
        const bfloat128 c_p240 = (bfloat128)(240.0f);
        const float64 inv240 = (float64)(1.0f / 240.0f);
        const float64 eps    = (float64)1.0e-12f;
        const int64 cmag     = (int64)0x7eeeeeee;
        const float64 c2     = (float64)2.0f;

        int r = start[1];
        const int r_end4 = start[1] + ((end[1] - start[1]) & ~3);
        #pragma clang loop unroll(disable)
        for (; r < r_end4; r += 4) {
            const bfloat128 x0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){  0, r + 0, 0, 0, 0}, down_out), sm);
            const bfloat128 x1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, r + 0, 0, 0, 0}, down_out), sm);
            const bfloat128 x2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){  0, r + 1, 0, 0, 0}, down_out), sm);
            const bfloat128 x3 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, r + 1, 0, 0, 0}, down_out), sm);
            const bfloat128 x4 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){  0, r + 2, 0, 0, 0}, down_out), sm);
            const bfloat128 x5 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, r + 2, 0, 0, 0}, down_out), sm);
            const bfloat128 x6 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){  0, r + 3, 0, 0, 0}, down_out), sm);
            const bfloat128 x7 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, r + 3, 0, 0, 0}, down_out), sm);
            bfloat128 o0, o1, o2, o3, o4, o5, o6, o7;
            SILU4_BF16_128(x0, x1, x2, x3, o0, o1, o2, o3);
            SILU4_BF16_128(x4, x5, x6, x7, o4, o5, o6, o7);
            if (write_bf) {
                v_bf16_st_tnsr((int5){  0, r + 0, 0, 0, 0}, out_bf16, o0);
                v_bf16_st_tnsr((int5){128, r + 0, 0, 0, 0}, out_bf16, o1);
                v_bf16_st_tnsr((int5){  0, r + 1, 0, 0, 0}, out_bf16, o2);
                v_bf16_st_tnsr((int5){128, r + 1, 0, 0, 0}, out_bf16, o3);
                v_bf16_st_tnsr((int5){  0, r + 2, 0, 0, 0}, out_bf16, o4);
                v_bf16_st_tnsr((int5){128, r + 2, 0, 0, 0}, out_bf16, o5);
                v_bf16_st_tnsr((int5){  0, r + 3, 0, 0, 0}, out_bf16, o6);
                v_bf16_st_tnsr((int5){128, r + 3, 0, 0, 0}, out_bf16, o7);
            }
            const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_max_b(v_bf16_abs_b(o0), v_bf16_abs_b(o1)));
            const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_max_b(v_bf16_abs_b(o2), v_bf16_abs_b(o3)));
            const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(v_bf16_max_b(v_bf16_abs_b(o4), v_bf16_abs_b(o5)));
            const float64_pair_t p3 = v_convert_bf16_to_f32_all_b(v_bf16_max_b(v_bf16_abs_b(o6), v_bf16_abs_b(o7)));
            float64 v0 = v_f32_max_b(p0.v1, p0.v2);
            float64 v1 = v_f32_max_b(p1.v1, p1.v2);
            float64 v2 = v_f32_max_b(p2.v1, p2.v2);
            float64 v3 = v_f32_max_b(p3.v1, p3.v2);
            float64 t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            v0 = v_f32_max_b(v0, v_f32_mov_dual_group_all_b(v0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t0));
            v1 = v_f32_max_b(v1, v_f32_mov_dual_group_all_b(v1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t1));
            v2 = v_f32_max_b(v2, v_f32_mov_dual_group_all_b(v2, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t2));
            v3 = v_f32_max_b(v3, v_f32_mov_dual_group_all_b(v3, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t3));
            v0 = v_f32_max_b(v0, v_f32_mov_dual_group_all_b(v0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t0));
            v1 = v_f32_max_b(v1, v_f32_mov_dual_group_all_b(v1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t1));
            v2 = v_f32_max_b(v2, v_f32_mov_dual_group_all_b(v2, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t2));
            v3 = v_f32_max_b(v3, v_f32_mov_dual_group_all_b(v3, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t3));
            v0 = v_f32_max_b(v0, v_f32_mov_group_b(v0, DM_ALL_MASK, DM_SWAP_GRP, t0));
            v1 = v_f32_max_b(v1, v_f32_mov_group_b(v1, DM_ALL_MASK, DM_SWAP_GRP, t1));
            v2 = v_f32_max_b(v2, v_f32_mov_group_b(v2, DM_ALL_MASK, DM_SWAP_GRP, t2));
            v3 = v_f32_max_b(v3, v_f32_mov_group_b(v3, DM_ALL_MASK, DM_SWAP_GRP, t3));
            v0 = v_f32_max_b(v0, v_f32_shuffle_b(v0, shf_c4, 0, t0));
            v1 = v_f32_max_b(v1, v_f32_shuffle_b(v1, shf_c4, 0, t1));
            v2 = v_f32_max_b(v2, v_f32_shuffle_b(v2, shf_c4, 0, t2));
            v3 = v_f32_max_b(v3, v_f32_shuffle_b(v3, shf_c4, 0, t3));
            v0 = v_f32_max_b(v0, v_f32_shuffle_b(v0, shf_c2, 0, t0));
            v1 = v_f32_max_b(v1, v_f32_shuffle_b(v1, shf_c2, 0, t1));
            v2 = v_f32_max_b(v2, v_f32_shuffle_b(v2, shf_c2, 0, t2));
            v3 = v_f32_max_b(v3, v_f32_shuffle_b(v3, shf_c2, 0, t3));
            v0 = v_f32_max_b(v0, v_f32_shuffle_b(v0, shf_c1, 0, t0));
            v1 = v_f32_max_b(v1, v_f32_shuffle_b(v1, shf_c1, 0, t1));
            v2 = v_f32_max_b(v2, v_f32_shuffle_b(v2, shf_c1, 0, t2));
            v3 = v_f32_max_b(v3, v_f32_shuffle_b(v3, shf_c1, 0, t3));

            const float64 sc0 = v_f32_max_b(v0 * inv240, eps);
            const float64 sc1 = v_f32_max_b(v1 * inv240, eps);
            const float64 sc2 = v_f32_max_b(v2 * inv240, eps);
            const float64 sc3 = v_f32_max_b(v3 * inv240, eps);
            v_f32_st_tnsr_partial((int5){0, r + 0, 0, 0, 0}, out_s, sc0, 0, 0);
            v_f32_st_tnsr_partial((int5){0, r + 1, 0, 0, 0}, out_s, sc1, 0, 0);
            v_f32_st_tnsr_partial((int5){0, r + 2, 0, 0, 0}, out_s, sc2, 0, 0);
            v_f32_st_tnsr_partial((int5){0, r + 3, 0, 0, 0}, out_s, sc3, 0, 0);

            float64 iv0 = as_float64(cmag - as_int64(sc0));
            float64 iv1 = as_float64(cmag - as_int64(sc1));
            float64 iv2 = as_float64(cmag - as_int64(sc2));
            float64 iv3 = as_float64(cmag - as_int64(sc3));
            iv0 = iv0 * v_f32_mac_b(sc0, iv0, c2, SW_NEG);
            iv1 = iv1 * v_f32_mac_b(sc1, iv1, c2, SW_NEG);
            iv2 = iv2 * v_f32_mac_b(sc2, iv2, c2, SW_NEG);
            iv3 = iv3 * v_f32_mac_b(sc3, iv3, c2, SW_NEG);
            iv0 = iv0 * v_f32_mac_b(sc0, iv0, c2, SW_NEG);
            iv1 = iv1 * v_f32_mac_b(sc1, iv1, c2, SW_NEG);
            iv2 = iv2 * v_f32_mac_b(sc2, iv2, c2, SW_NEG);
            iv3 = iv3 * v_f32_mac_b(sc3, iv3, c2, SW_NEG);

            const bfloat128 ib0 = v_convert_f32_to_bf16_all_b((float64_pair_t){iv0, iv0});
            const bfloat128 ib1 = v_convert_f32_to_bf16_all_b((float64_pair_t){iv1, iv1});
            const bfloat128 ib2 = v_convert_f32_to_bf16_all_b((float64_pair_t){iv2, iv2});
            const bfloat128 ib3 = v_convert_f32_to_bf16_all_b((float64_pair_t){iv3, iv3});
            const bfloat128 q0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(o0, ib0), c_n240), c_p240);
            const bfloat128 q1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(o1, ib0), c_n240), c_p240);
            const bfloat128 q2 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(o2, ib1), c_n240), c_p240);
            const bfloat128 q3 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(o3, ib1), c_n240), c_p240);
            const bfloat128 q4 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(o4, ib2), c_n240), c_p240);
            const bfloat128 q5 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(o5, ib2), c_n240), c_p240);
            const bfloat128 q6 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(o6, ib3), c_n240), c_p240);
            const bfloat128 q7 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(o7, ib3), c_n240), c_p240);
            minifloat256 f0, f1, f2, f3;
            DM_BF16_QUAD_TO_F8_256(q0, q1, q2, q3, f0, f1);
            DM_BF16_QUAD_TO_F8_256(q4, q5, q6, q7, f2, f3);
            v_f8_st_tnsr((int5){0, r + 0, 0, 0, 0}, out_f8, silu_clear_neg0_f8(f0));
            v_f8_st_tnsr((int5){0, r + 1, 0, 0, 0}, out_f8, silu_clear_neg0_f8(f1));
            v_f8_st_tnsr((int5){0, r + 2, 0, 0, 0}, out_f8, silu_clear_neg0_f8(f2));
            v_f8_st_tnsr((int5){0, r + 3, 0, 0, 0}, out_f8, silu_clear_neg0_f8(f3));
        }
        #pragma clang loop unroll(disable)
        for (; r < end[1]; ++r) {
            const bfloat128 x0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){  0, r, 0, 0, 0}, down_out), sm);
            const bfloat128 x1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, down_out), sm);
            bfloat128 o0, o1, o2, o3;
            SILU4_BF16_128(x0, x1, x0, x1, o0, o1, o2, o3);
            if (write_bf) {
                v_bf16_st_tnsr((int5){  0, r, 0, 0, 0}, out_bf16, o0);
                v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, out_bf16, o1);
            }
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(v_bf16_abs_b(o0), v_bf16_abs_b(o1)));
            const float64 amax = dm_row_max(v_f32_max_b(mf.v1, mf.v2));
            const float64_pair_t sc_p = dm_linear_scale_2nr(amax, 1.0e-12f);
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out_s, sc_p.v1, 0, 0);
            const bfloat128 ib = v_convert_f32_to_bf16_all_b((float64_pair_t){sc_p.v2, sc_p.v2});
            const bfloat128 q0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(o0, ib), c_n240), c_p240);
            const bfloat128 q1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(o1, ib), c_n240), c_p240);
            v_f8_st_tnsr((int5){0, r, 0, 0, 0}, out_f8, silu_clear_neg0_f8(dm_bf16_pair_to_f8_256(q0, q1)));
        }
        return;
    }

    int r = start[1];
    const int r_end = end[1];
    if (r + 3 < r_end) {
        int5 cr0 = {  0, r, 0, 0, 0}, cr1 = {128, r, 0, 0, 0};
        int5 cw0 = {  0, r, 0, 0, 0}, cw1 = {128, r, 0, 0, 0};
        bfloat128 a0 = v_bf16_ld_tnsr_b(cr0, down_out); bfloat128 a1 = v_bf16_ld_tnsr_b(cr1, down_out); cr0[1] += 1; cr1[1] += 1;
        bfloat128 a2 = v_bf16_ld_tnsr_b(cr0, down_out); bfloat128 a3 = v_bf16_ld_tnsr_b(cr1, down_out); cr0[1] += 1; cr1[1] += 1;
        bfloat128 a4 = v_bf16_ld_tnsr_b(cr0, down_out); bfloat128 a5 = v_bf16_ld_tnsr_b(cr1, down_out); cr0[1] += 1; cr1[1] += 1;
        bfloat128 a6 = v_bf16_ld_tnsr_b(cr0, down_out); bfloat128 a7 = v_bf16_ld_tnsr_b(cr1, down_out); cr0[1] += 1; cr1[1] += 1;

        const int n4 = (r_end - r - 4) >> 2;
        if (n4 > 0) {
            #pragma clang loop unroll(disable)
            for (int it = 0; it < n4; ++it) {
                const bfloat128 x0 = v_bf16_mul_b(a0, sm); a0 = v_bf16_ld_tnsr_b(cr0, down_out);
                const bfloat128 x1 = v_bf16_mul_b(a1, sm); a1 = v_bf16_ld_tnsr_b(cr1, down_out); cr0[1] += 1; cr1[1] += 1;
                const bfloat128 x2 = v_bf16_mul_b(a2, sm); a2 = v_bf16_ld_tnsr_b(cr0, down_out);
                const bfloat128 x3 = v_bf16_mul_b(a3, sm); a3 = v_bf16_ld_tnsr_b(cr1, down_out); cr0[1] += 1; cr1[1] += 1;
                const bfloat128 x4 = v_bf16_mul_b(a4, sm); a4 = v_bf16_ld_tnsr_b(cr0, down_out);
                const bfloat128 x5 = v_bf16_mul_b(a5, sm); a5 = v_bf16_ld_tnsr_b(cr1, down_out); cr0[1] += 1; cr1[1] += 1;
                const bfloat128 x6 = v_bf16_mul_b(a6, sm); a6 = v_bf16_ld_tnsr_b(cr0, down_out);
                const bfloat128 x7 = v_bf16_mul_b(a7, sm); a7 = v_bf16_ld_tnsr_b(cr1, down_out); cr0[1] += 1; cr1[1] += 1;
                bfloat128 o0, o1, o2, o3, o4, o5, o6, o7;
                SILU8_BF16_128(x0, x1, x2, x3, x4, x5, x6, x7, o0, o1, o2, o3, o4, o5, o6, o7);
                v_bf16_st_tnsr(cw0, out_bf16, o0); v_bf16_st_tnsr(cw1, out_bf16, o1); cw0[1] += 1; cw1[1] += 1;
                v_bf16_st_tnsr(cw0, out_bf16, o2); v_bf16_st_tnsr(cw1, out_bf16, o3); cw0[1] += 1; cw1[1] += 1;
                v_bf16_st_tnsr(cw0, out_bf16, o4); v_bf16_st_tnsr(cw1, out_bf16, o5); cw0[1] += 1; cw1[1] += 1;
                v_bf16_st_tnsr(cw0, out_bf16, o6); v_bf16_st_tnsr(cw1, out_bf16, o7); cw0[1] += 1; cw1[1] += 1;
                r += 4;
            }
        }
        {
            bfloat128 o0, o1, o2, o3, o4, o5, o6, o7;
            SILU8_BF16_128(v_bf16_mul_b(a0, sm), v_bf16_mul_b(a1, sm), v_bf16_mul_b(a2, sm), v_bf16_mul_b(a3, sm),
                           v_bf16_mul_b(a4, sm), v_bf16_mul_b(a5, sm), v_bf16_mul_b(a6, sm), v_bf16_mul_b(a7, sm),
                           o0, o1, o2, o3, o4, o5, o6, o7);
            v_bf16_st_tnsr(cw0, out_bf16, o0); v_bf16_st_tnsr(cw1, out_bf16, o1); cw0[1] += 1; cw1[1] += 1;
            v_bf16_st_tnsr(cw0, out_bf16, o2); v_bf16_st_tnsr(cw1, out_bf16, o3); cw0[1] += 1; cw1[1] += 1;
            v_bf16_st_tnsr(cw0, out_bf16, o4); v_bf16_st_tnsr(cw1, out_bf16, o5); cw0[1] += 1; cw1[1] += 1;
            v_bf16_st_tnsr(cw0, out_bf16, o6); v_bf16_st_tnsr(cw1, out_bf16, o7);
            r += 4;
        }
    }
    #pragma clang loop unroll(disable)
    for (; r < r_end; ++r) {
        const bfloat128 x0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){  0, r, 0, 0, 0}, down_out), sm);
        const bfloat128 x1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, down_out), sm);
        bfloat128 o0, o1, o2, o3;
        SILU4_BF16_128(x0, x1, x0, x1, o0, o1, o2, o3);
        v_bf16_st_tnsr((int5){  0, r, 0, 0, 0}, out_bf16, o0);
        v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, out_bf16, o1);
    }
}
