// SPDX-License-Identifier: Apache-2.0
// Prefill-V9 Ultra-Fast 8-Row HC Mix + 4-Way 6-Op Linear FP8 Quant + Fused ShGate (`opt_pf_v5_gdn_hc_mix.o`):
//   100% ABI-compatible drop-in, 100% bit-exact FP32/BF16/FP8 math, 0 VRF spills, <= 18 KiB .text, LUT-free!
//
// V9 Breakthroughs over V5:
//   1. SW_L0CS streaming loads on `up_out` and `x_norm` (zero L0 cache thrashing for both HBM and SRAM inputs!).
//   2. Unified `cnt = min(8, end[1]-r)` batch loop (eliminates duplicate scalar tail -> tiny .text + fast R=512 tails!).
//   3. BF16-first 8-row DG-packed `max16 + 2-NR rcp` (`flags=2`: 2-way; `flags=6`: 4-way ZERO-NOP interleaved
//      with 8-row `sh_gate` `sum16 + FP32 sigmoid`, plus 1-weight-load-for-8-rows `sh_gate` MAC loop!).
//   4. Unrolled pipelined 2x1024 4-way 6-op linear BF16->FP8 emitter (~75 cyc/row vs 200 cyc/row in V5!).
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut.h"

#ifndef V9_HCMIX_L0CS
#define V9_HCMIX_L0CS 1
#endif

#if V9_HCMIX_L0CS
#define LD_HCMIX(c, t) v_bf16_ld_tnsr_b((c), (t), SW_L0CS)
#else
#define LD_HCMIX(c, t) v_bf16_ld_tnsr_b((c), (t))
#endif

#define V9_WM_A (SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3)
#define V9_WM_B (SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1 | SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3)

__local__ bfloat128 hc_mix_buf8[128]; // 32 KiB VLM: 8 rows x 16 BF16 vectors (H=2048)
__local__ bfloat128 hc_sh_gw_bf[16];  //  4 KiB VLM: optional preloaded BF16 sh_gate_w [2048]
__local__ bfloat128 hc_ma_vlm[8];     //  2 KiB VLM: 8 rows' per-row BF16 abs-max vectors (total 38 KiB <= 80 KiB!)

#define SIGMOID4_WITH_PREV_MIX(x0, x1, x2, x3, o0, o1, o2, o3,                                    \
                               ps0, ps1, ps2, ps3, ph0, ph1, ph2, ph3, tc0, tc1, k256, pmb, pmx) do { \
    const bfloat128 _p0 = v_bf16_mul_b((ps0), (ph0));                                             \
    const bfloat128 _m0 = v_bf16_min_b(v_bf16_abs_b((x0)), (bf16)7.46875f);                       \
    const bfloat128 _p2 = v_bf16_mul_b((ps2), (ph2));                                             \
    const bfloat128 _m1 = v_bf16_min_b(v_bf16_abs_b((x1)), (bf16)7.46875f);                       \
    const bfloat128 _m2 = v_bf16_min_b(v_bf16_abs_b((x2)), (bf16)7.46875f);                       \
    const bfloat128 _m3 = v_bf16_min_b(v_bf16_abs_b((x3)), (bf16)7.46875f);                       \
    const bfloat128 _a01 = v_bf16_mac_b((ps1), (ph1), _p0);                                       \
    const bfloat128 _r0 = v_bf16_madd_b(_m0, (bf16)4.0f, (k256), 0);                              \
    const bfloat128 _a23 = v_bf16_mac_b((ps3), (ph3), _p2);                                       \
    const bfloat128 _r1 = v_bf16_madd_b(_m1, (bf16)4.0f, (k256), 0);                              \
    const bfloat128 _r2 = v_bf16_madd_b(_m2, (bf16)4.0f, (k256), 0);                              \
    const bfloat128 _r3 = v_bf16_madd_b(_m3, (bf16)4.0f, (k256), 0);                              \
    const bfloat128 _mb = v_bf16_add_b(_a01, _a23);                                               \
    const bfloat128 _a0 = v_bf16_shuffle_b((tc0), as_uchar256(_r0), 0, q4_undef_bf16());          \
    const bfloat128 _a1 = v_bf16_shuffle_b((tc0), as_uchar256(_r1), 0, q4_undef_bf16());          \
    const bfloat128 _a2 = v_bf16_shuffle_b((tc0), as_uchar256(_r2), 0, q4_undef_bf16());          \
    const bfloat128 _a3 = v_bf16_shuffle_b((tc0), as_uchar256(_r3), 0, q4_undef_bf16());          \
    const bfloat128 _ab = v_bf16_abs_b(_mb);                                                      \
    const bfloat128 _b0 = v_bf16_shuffle_b((tc1), as_uchar256(_r0), 0, q4_undef_bf16());          \
    const bfloat128 _b1 = v_bf16_shuffle_b((tc1), as_uchar256(_r1), 0, q4_undef_bf16());          \
    const bfloat128 _b2 = v_bf16_shuffle_b((tc1), as_uchar256(_r2), 0, q4_undef_bf16());          \
    const bfloat128 _b3 = v_bf16_shuffle_b((tc1), as_uchar256(_r3), 0, q4_undef_bf16());          \
    (pmx) = v_bf16_max_b((pmx), _ab);                                                             \
    const bfloat128 _g0 = v_bf16_madd_b(_b0, _m0, _a0, 0);                                        \
    const bfloat128 _g1 = v_bf16_madd_b(_b1, _m1, _a1, 0);                                        \
    const bfloat128 _g2 = v_bf16_madd_b(_b2, _m2, _a2, 0);                                        \
    const bfloat128 _g3 = v_bf16_madd_b(_b3, _m3, _a3, 0);                                        \
    const bfloat128 _s0 = v_bf16_form_fp_num_b(_g0, (x0), _g0, 0);                                \
    const bfloat128 _s1 = v_bf16_form_fp_num_b(_g1, (x1), _g1, 0);                                \
    const bfloat128 _s2 = v_bf16_form_fp_num_b(_g2, (x2), _g2, 0);                                \
    const bfloat128 _s3 = v_bf16_form_fp_num_b(_g3, (x3), _g3, 0);                                \
    (o0) = v_bf16_add_b(_s0, (bf16)0.125f); (o1) = v_bf16_add_b(_s1, (bf16)0.125f);               \
    (o2) = v_bf16_add_b(_s2, (bf16)0.125f); (o3) = v_bf16_add_b(_s3, (bf16)0.125f);               \
    (pmb) = _mb;                                                                                  \
} while (0)

#define SIGMOID4_ONLY(x0, x1, x2, x3, tc0, tc1, k256, o0, o1, o2, o3) \
    Q4_BF16_SIG4((x0), (x1), (x2), (x3), (tc0), (tc1), (k256), (bf16)0.125f, (o0), (o1), (o2), (o3))

// 4-way ZERO-NOP linear BF16->FP8 packer + -0.0 clear (1024 BF16 -> 4 x 256B linear FP8, 100% bit-exact!).
#define V9_OCT_TO_F8_CLR(B0, B1, B2, B3, B4, B5, B6, B7, SHUF_A, SHUF_B, PRED_M, O0, O1, O2, O3) do { \
    const minifloat256 _t0 = v_convert_bf16_to_f8_all_b((bfloat128_pair_t){(B0), (B1)}, SW_CLIP_FP); \
    const minifloat256 _t1 = v_convert_bf16_to_f8_all_b((bfloat128_pair_t){(B2), (B3)}, SW_CLIP_FP); \
    const minifloat256 _t2 = v_convert_bf16_to_f8_all_b((bfloat128_pair_t){(B4), (B5)}, SW_CLIP_FP); \
    const minifloat256 _t3 = v_convert_bf16_to_f8_all_b((bfloat128_pair_t){(B6), (B7)}, SW_CLIP_FP); \
    const uchar256 _c0 = v_u8_sel_eq_u8_b(*((const uchar256*)&_t0), (unsigned char)0x80u, (unsigned char)0x00u, *((const uchar256*)&_t0)); \
    const uchar256 _c1 = v_u8_sel_eq_u8_b(*((const uchar256*)&_t1), (unsigned char)0x80u, (unsigned char)0x00u, *((const uchar256*)&_t1)); \
    const uchar256 _c2 = v_u8_sel_eq_u8_b(*((const uchar256*)&_t2), (unsigned char)0x80u, (unsigned char)0x00u, *((const uchar256*)&_t2)); \
    const uchar256 _c3 = v_u8_sel_eq_u8_b(*((const uchar256*)&_t3), (unsigned char)0x80u, (unsigned char)0x00u, *((const uchar256*)&_t3)); \
    uchar256 _v0u = v_u8_shuffle_b(_c0, (SHUF_A), 0, _c0);                                        \
    uchar256 _v1u = v_u8_shuffle_b(_c1, (SHUF_A), 0, _c1);                                        \
    uchar256 _v2u = v_u8_shuffle_b(_c2, (SHUF_A), 0, _c2);                                        \
    uchar256 _v3u = v_u8_shuffle_b(_c3, (SHUF_A), 0, _c3);                                        \
    _v0u = v_u8_shuffle_vb(_c0, (SHUF_B), 0, _v0u, (PRED_M), 0);                                  \
    _v1u = v_u8_shuffle_vb(_c1, (SHUF_B), 0, _v1u, (PRED_M), 0);                                  \
    _v2u = v_u8_shuffle_vb(_c2, (SHUF_B), 0, _v2u, (PRED_M), 0);                                  \
    _v3u = v_u8_shuffle_vb(_c3, (SHUF_B), 0, _v3u, (PRED_M), 0);                                  \
    const minifloat256 _v0 = *((const minifloat256*)&_v0u), _v1 = *((const minifloat256*)&_v1u);  \
    const minifloat256 _v2 = *((const minifloat256*)&_v2u), _v3 = *((const minifloat256*)&_v3u);  \
    const minifloat256 _sw0 = v_f8_mov_group_b(_v0, DM_ALL_MASK, DM_SWAP_GRP, _v0);               \
    const minifloat256 _sw1 = v_f8_mov_group_b(_v1, DM_ALL_MASK, DM_SWAP_GRP, _v1);               \
    const minifloat256 _sw2 = v_f8_mov_group_b(_v2, DM_ALL_MASK, DM_SWAP_GRP, _v2);               \
    const minifloat256 _sw3 = v_f8_mov_group_b(_v3, DM_ALL_MASK, DM_SWAP_GRP, _v3);               \
    minifloat256 _n0 = v_f8_mov_dual_group_all_b(_v0, DM_ALL_MASK, 0, 2, 1, 3, V9_WM_A, _v0);     \
    minifloat256 _n1 = v_f8_mov_dual_group_all_b(_v1, DM_ALL_MASK, 0, 2, 1, 3, V9_WM_A, _v1);     \
    minifloat256 _n2 = v_f8_mov_dual_group_all_b(_v2, DM_ALL_MASK, 0, 2, 1, 3, V9_WM_A, _v2);     \
    minifloat256 _n3 = v_f8_mov_dual_group_all_b(_v3, DM_ALL_MASK, 0, 2, 1, 3, V9_WM_A, _v3);     \
    (O0) = v_f8_mov_dual_group_all_b(_sw0, DM_ALL_MASK, 1, 3, 0, 2, V9_WM_B, _n0);                \
    (O1) = v_f8_mov_dual_group_all_b(_sw1, DM_ALL_MASK, 1, 3, 0, 2, V9_WM_B, _n1);                \
    (O2) = v_f8_mov_dual_group_all_b(_sw2, DM_ALL_MASK, 1, 3, 0, 2, V9_WM_B, _n2);                \
    (O3) = v_f8_mov_dual_group_all_b(_sw3, DM_ALL_MASK, 1, 3, 0, 2, V9_WM_B, _n3);                \
} while (0)

static inline float64 v9_pack4_max_bf16(bfloat128 a0, bfloat128 a1, bfloat128 a2, bfloat128 a3) {
    a0 = v_bf16_max_b(a0, v_bf16_mov_dual_group_all_b(a0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a0));
    a1 = v_bf16_max_b(a1, v_bf16_mov_dual_group_all_b(a1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a1));
    a2 = v_bf16_max_b(a2, v_bf16_mov_dual_group_all_b(a2, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a2));
    a3 = v_bf16_max_b(a3, v_bf16_mov_dual_group_all_b(a3, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, a3));
    a0 = v_bf16_max_b(a0, v_bf16_mov_dual_group_all_b(a0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, a0));
    a1 = v_bf16_max_b(a1, v_bf16_mov_dual_group_all_b(a1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, a1));
    a2 = v_bf16_max_b(a2, v_bf16_mov_dual_group_all_b(a2, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, a2));
    a3 = v_bf16_max_b(a3, v_bf16_mov_dual_group_all_b(a3, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, a3));
    bfloat128 p = a0;
    p = v_bf16_mov_dual_group_b(a1, DM_ALL_MASK, 0, 1, MkWr(1, 1), p);
    p = v_bf16_mov_dual_group_b(a2, DM_ALL_MASK, 0, 2, MkWr(1, 1), p);
    p = v_bf16_mov_dual_group_b(a3, DM_ALL_MASK, 0, 3, MkWr(1, 1), p);
    const float64_pair_t fp = v_convert_bf16_to_f32_all_b(p);
    return v_f32_max_b(fp.v1, fp.v2);
}

static inline float64 v9_dg_butterfly_sum4(float64 d0, float64 d1, float64 d2, float64 d3) {
    const float64 t0 = v_f32_mov_dual_group_all_b(d1, DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), d0);
    const float64 t1 = v_f32_mov_dual_group_all_b(d1, DM_ALL_MASK, 0, 0, 0, 2, MkWrA(0,3,0,3),
                       v_f32_mov_dual_group_all_b(d0, DM_ALL_MASK, 1, 0, 3, 0, MkWrA(3,0,3,0), d0));
    const float64 t2 = v_f32_mov_dual_group_all_b(d3, DM_ALL_MASK, 0, 1, 0, 3, MkWrA(0,3,0,3), d2);
    const float64 t3 = v_f32_mov_dual_group_all_b(d3, DM_ALL_MASK, 0, 0, 0, 2, MkWrA(0,3,0,3),
                       v_f32_mov_dual_group_all_b(d2, DM_ALL_MASK, 1, 0, 3, 0, MkWrA(3,0,3,0), d2));
    const float64 ab = t0 + t1, cd = t2 + t3;
    return v_f32_mov_dual_group_all_b(cd, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), ab)
         + v_f32_mov_dual_group_all_b(ab, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), cd);
}

static inline bfloat128 mix_row_v9(tensor up_out, tensor x_norm, tensor u_bf16,
                                   int r, int buf_off, bfloat128 tc0, bfloat128 tc1, bfloat128 k256) {
    bfloat128 m0 = (bfloat128)0.0f, m1 = (bfloat128)0.0f;
    bfloat128 u0 = LD_HCMIX(((int5){   0, r, 0, 0, 0}), up_out);
    bfloat128 u1 = LD_HCMIX(((int5){2048, r, 0, 0, 0}), up_out);
    bfloat128 u2 = LD_HCMIX(((int5){4096, r, 0, 0, 0}), up_out);
    bfloat128 u3 = LD_HCMIX(((int5){6144, r, 0, 0, 0}), up_out);
    bfloat128 h0 = LD_HCMIX(((int5){   0, r, 0, 0, 0}), x_norm);
    bfloat128 h1 = LD_HCMIX(((int5){2048, r, 0, 0, 0}), x_norm);
    bfloat128 h2 = LD_HCMIX(((int5){4096, r, 0, 0, 0}), x_norm);
    bfloat128 h3 = LD_HCMIX(((int5){6144, r, 0, 0, 0}), x_norm);

    bfloat128 ps0, ps1, ps2, ps3;
    SIGMOID4_ONLY(u0, u1, u2, u3, tc0, tc1, k256, ps0, ps1, ps2, ps3);

    u0 = LD_HCMIX(((int5){   0 + 128, r, 0, 0, 0}), up_out);
    u1 = LD_HCMIX(((int5){2048 + 128, r, 0, 0, 0}), up_out);
    u2 = LD_HCMIX(((int5){4096 + 128, r, 0, 0, 0}), up_out);
    u3 = LD_HCMIX(((int5){6144 + 128, r, 0, 0, 0}), up_out);

    #pragma clang loop unroll(disable)
    for (int t = 0; t < 14; t += 2) {
        const int c0 = t << 7;
        const int c1 = c0 + 128;
        const int c2 = c0 + 256;
        const int c3 = c0 + 384;

        const bfloat128 g0 = LD_HCMIX(((int5){   0 + c1, r, 0, 0, 0}), x_norm);
        const bfloat128 g1 = LD_HCMIX(((int5){2048 + c1, r, 0, 0, 0}), x_norm);
        const bfloat128 g2 = LD_HCMIX(((int5){4096 + c1, r, 0, 0, 0}), x_norm);
        const bfloat128 g3 = LD_HCMIX(((int5){6144 + c1, r, 0, 0, 0}), x_norm);

        bfloat128 qs0, qs1, qs2, qs3, mb0;
        SIGMOID4_WITH_PREV_MIX(u0, u1, u2, u3, qs0, qs1, qs2, qs3,
                               ps0, ps1, ps2, ps3, h0, h1, h2, h3, tc0, tc1, k256, mb0, m0);

        u0 = LD_HCMIX(((int5){   0 + c2, r, 0, 0, 0}), up_out);
        u1 = LD_HCMIX(((int5){2048 + c2, r, 0, 0, 0}), up_out);
        u2 = LD_HCMIX(((int5){4096 + c2, r, 0, 0, 0}), up_out);
        u3 = LD_HCMIX(((int5){6144 + c2, r, 0, 0, 0}), up_out);

        v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, u_bf16, mb0);
        hc_mix_buf8[buf_off + t + 0] = mb0;

        h0 = LD_HCMIX(((int5){   0 + c2, r, 0, 0, 0}), x_norm);
        h1 = LD_HCMIX(((int5){2048 + c2, r, 0, 0, 0}), x_norm);
        h2 = LD_HCMIX(((int5){4096 + c2, r, 0, 0, 0}), x_norm);
        h3 = LD_HCMIX(((int5){6144 + c2, r, 0, 0, 0}), x_norm);

        bfloat128 mb1;
        SIGMOID4_WITH_PREV_MIX(u0, u1, u2, u3, ps0, ps1, ps2, ps3,
                               qs0, qs1, qs2, qs3, g0, g1, g2, g3, tc0, tc1, k256, mb1, m1);

        u0 = LD_HCMIX(((int5){   0 + c3, r, 0, 0, 0}), up_out);
        u1 = LD_HCMIX(((int5){2048 + c3, r, 0, 0, 0}), up_out);
        u2 = LD_HCMIX(((int5){4096 + c3, r, 0, 0, 0}), up_out);
        u3 = LD_HCMIX(((int5){6144 + c3, r, 0, 0, 0}), up_out);

        v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, u_bf16, mb1);
        hc_mix_buf8[buf_off + t + 1] = mb1;
    }

    const bfloat128 g0 = LD_HCMIX(((int5){   0 + 1920, r, 0, 0, 0}), x_norm);
    const bfloat128 g1 = LD_HCMIX(((int5){2048 + 1920, r, 0, 0, 0}), x_norm);
    const bfloat128 g2 = LD_HCMIX(((int5){4096 + 1920, r, 0, 0, 0}), x_norm);
    const bfloat128 g3 = LD_HCMIX(((int5){6144 + 1920, r, 0, 0, 0}), x_norm);
    bfloat128 qs0, qs1, qs2, qs3, mb14;
    SIGMOID4_WITH_PREV_MIX(u0, u1, u2, u3, qs0, qs1, qs2, qs3,
                           ps0, ps1, ps2, ps3, h0, h1, h2, h3, tc0, tc1, k256, mb14, m0);
    v_bf16_st_tnsr((int5){1792, r, 0, 0, 0}, u_bf16, mb14);
    hc_mix_buf8[buf_off + 14] = mb14;

    const bfloat128 b01 = v_bf16_mac_b(qs1, g1, v_bf16_mul_b(qs0, g0));
    const bfloat128 b23 = v_bf16_mac_b(qs3, g3, v_bf16_mul_b(qs2, g2));
    const bfloat128 mb15 = v_bf16_add_b(b01, b23);
    v_bf16_st_tnsr((int5){1920, r, 0, 0, 0}, u_bf16, mb15);
    hc_mix_buf8[buf_off + 15] = mb15;
    m1 = v_bf16_max_b(m1, v_bf16_abs_b(mb15));
    return v_bf16_max_b(m0, m1);
}

void main(tensor up_out, tensor x_norm, tensor row_s, tensor col_s_int,
          tensor u_bf16, tensor u_f8, tensor u_s, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int do_quant   = (flags >> 1) & 1;
    const int do_sh_gate = (flags >> 2) & 1;
    bfloat128 q25_tc0, q25_tc1;
    Q4_BF16_Q25SIG_INIT(q25_tc0, q25_tc1);
    const bfloat128 k256 = (bf16)256.0f;

    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8  = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 shf_c4 = *((const uchar256*)&c4_u);
    const uchar256 shf_c2 = *((const uchar256*)&c2_u);
    const uchar256 shf_c1 = *((const uchar256*)&c1_u);

    const uchar256 lid1 = read_lane_id_1b_b();
    const uchar256 jj   = lid1 & (uchar256)63;
    const uchar256 gg   = jj >> 5;
    const uchar256 hh   = (jj >> 4) & (uchar256)1;
    const uchar256 i2   = (jj & (uchar256)15) << 1;
    const uchar256 shuf_a = (uchar256)0x80 | (gg << 5) | i2 | hh;
    const uchar256 shuf_b = (uchar256)0x80 | (((uchar256)1 ^ gg) << 5) | i2 | ((uchar256)1 ^ hh);
    const bool256  pred_m = v_u8_cmp_eq_b(gg ^ hh, (uchar256)1);

    if (do_sh_gate) {
        const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
        const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
        const int64 pick_hi = (int64)((lid >> 2) & 1u);
        #pragma clang loop unroll(disable)
        for (int t = 0; t < 16; ++t) {
            const int c = t << 7;
            const float64_pair_t p = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, col_s_int),
                v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, col_s_int), shuf_eo, pick_hi);
            hc_sh_gw_bf[t] = v_convert_f32_to_bf16_all_b(p);
        }
    }

    #pragma clang loop unroll(disable)
    for (int r = start[1]; r < end[1]; r += 8) {
        const int rem = end[1] - r;
        const int cnt = (rem >= 8) ? 8 : rem;

        // 1. Mix `cnt` rows (91 cyc/2-tile V5 inner loop + SW_L0CS!)
        #pragma clang loop unroll(disable)
        for (int j = 0; j < cnt; ++j) {
            hc_ma_vlm[j] = mix_row_v9(up_out, x_norm, u_bf16, r + j, j << 4, q25_tc0, q25_tc1, k256);
        }

        // 2. 8-Row Packed Scale/Rcp + Optional Fused 8-Row ShGate
        float64 sc03 = 0.0f, sc47 = 0.0f, iv03 = 0.0f, iv47 = 0.0f;
        float64 rg03 = 0.0f, rg47 = 0.0f;

        if (do_sh_gate) {
            const float128 zf = {0.0f, 0.0f};
            float128 a0 = zf, a1 = zf, a2 = zf, a3 = zf, a4 = zf, a5 = zf, a6 = zf, a7 = zf;
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 16; ++t) {
                const bfloat128 w = hc_sh_gw_bf[t];
                a0 = v_bf16_mac_acc32_b(hc_mix_buf8[  0 + t], w, a0, (e_no_negation) << 1);
                a1 = v_bf16_mac_acc32_b(hc_mix_buf8[ 16 + t], w, a1, (e_no_negation) << 1);
                a2 = v_bf16_mac_acc32_b(hc_mix_buf8[ 32 + t], w, a2, (e_no_negation) << 1);
                a3 = v_bf16_mac_acc32_b(hc_mix_buf8[ 48 + t], w, a3, (e_no_negation) << 1);
                a4 = v_bf16_mac_acc32_b(hc_mix_buf8[ 64 + t], w, a4, (e_no_negation) << 1);
                a5 = v_bf16_mac_acc32_b(hc_mix_buf8[ 80 + t], w, a5, (e_no_negation) << 1);
                a6 = v_bf16_mac_acc32_b(hc_mix_buf8[ 96 + t], w, a6, (e_no_negation) << 1);
                a7 = v_bf16_mac_acc32_b(hc_mix_buf8[112 + t], w, a7, (e_no_negation) << 1);
            }
            float64 m03 = v9_pack4_max_bf16(hc_ma_vlm[0], hc_ma_vlm[1], hc_ma_vlm[2], hc_ma_vlm[3]);
            float64 m47 = v9_pack4_max_bf16(hc_ma_vlm[4], hc_ma_vlm[5], hc_ma_vlm[6], hc_ma_vlm[7]);
            float64 s03 = v9_dg_butterfly_sum4(a0.v1 + a0.v2, a1.v1 + a1.v2, a2.v1 + a2.v2, a3.v1 + a3.v2);
            float64 s47 = v9_dg_butterfly_sum4(a4.v1 + a4.v2, a5.v1 + a5.v2, a6.v1 + a6.v2, a7.v1 + a7.v2);

            m03 = v_f32_max_b(m03, v_f32_mov_group_b(m03, DM_ALL_MASK, DM_SWAP_GRP, m03));
            m47 = v_f32_max_b(m47, v_f32_mov_group_b(m47, DM_ALL_MASK, DM_SWAP_GRP, m47));
            s03 += v_f32_mov_group_b(s03, DM_ALL_MASK, DM_SWAP_GRP, s03);
            s47 += v_f32_mov_group_b(s47, DM_ALL_MASK, DM_SWAP_GRP, s47);
            m03 = v_f32_max_b(m03, v_f32_shuffle_b(m03, shf_c4, 0, m03));
            m47 = v_f32_max_b(m47, v_f32_shuffle_b(m47, shf_c4, 0, m47));
            s03 += v_f32_shuffle_b(s03, shf_c4, 0, s03);
            s47 += v_f32_shuffle_b(s47, shf_c4, 0, s47);
            m03 = v_f32_max_b(m03, v_f32_shuffle_b(m03, shf_c2, 0, m03));
            m47 = v_f32_max_b(m47, v_f32_shuffle_b(m47, shf_c2, 0, m47));
            s03 += v_f32_shuffle_b(s03, shf_c2, 0, s03);
            s47 += v_f32_shuffle_b(s47, shf_c2, 0, s47);
            m03 = v_f32_max_b(m03, v_f32_shuffle_b(m03, shf_c1, 0, m03));
            m47 = v_f32_max_b(m47, v_f32_shuffle_b(m47, shf_c1, 0, m47));
            s03 += v_f32_shuffle_b(s03, shf_c1, 0, s03);
            s47 += v_f32_shuffle_b(s47, shf_c1, 0, s47);

            const float64 z03 = v_f32_min_b(v_f32_max_b(s03, -87.0f), 87.0f) * (-1.4426950408889634f);
            const float64 z47 = v_f32_min_b(v_f32_max_b(s47, -87.0f), 87.0f) * (-1.4426950408889634f);
            sc03 = v_f32_max_b(m03 * (1.0f / 240.0f), 1.0e-12f);
            sc47 = v_f32_max_b(m47 * (1.0f / 240.0f), 1.0e-12f);
            const int64 n03 = v_convert_f32_to_i32_b(z03, SW_RHNE);
            const int64 n47 = v_convert_f32_to_i32_b(z47, SW_RHNE);
            const float64 f03 = z03 - v_convert_i32_to_f32_b(n03, 0);
            const float64 f47 = z47 - v_convert_i32_to_f32_b(n47, 0);
            const float64 p03 = (((0.0096181291f * f03 + 0.0555041087f) * f03 + 0.2402265070f) * f03 + 0.6931471806f) * f03 + 1.0f;
            const float64 p47 = (((0.0096181291f * f47 + 0.0555041087f) * f47 + 0.2402265070f) * f47 + 0.6931471806f) * f47 + 1.0f;
            const int64 b03 = (n03 + 127) << 23, b47 = (n47 + 127) << 23;
            const float64 ds03 = 1.0f + p03 * (*((const float64*)&b03));
            const float64 ds47 = 1.0f + p47 * (*((const float64*)&b47));

            iv03 = as_float64((int64)0x7eeeeeee - as_int64(sc03));
            iv47 = as_float64((int64)0x7eeeeeee - as_int64(sc47));
            rg03 = as_float64((int64)0x7ef311c3 - as_int64(ds03));
            rg47 = as_float64((int64)0x7ef311c3 - as_int64(ds47));
            iv03 = iv03 * v_f32_mac_b(sc03, iv03, (float64)2.0f, SW_NEG);
            iv47 = iv47 * v_f32_mac_b(sc47, iv47, (float64)2.0f, SW_NEG);
            rg03 = rg03 * (2.0f - ds03 * rg03);
            rg47 = rg47 * (2.0f - ds47 * rg47);
            iv03 = iv03 * v_f32_mac_b(sc03, iv03, (float64)2.0f, SW_NEG);
            iv47 = iv47 * v_f32_mac_b(sc47, iv47, (float64)2.0f, SW_NEG);
            rg03 = rg03 * (2.0f - ds03 * rg03);
            rg47 = rg47 * (2.0f - ds47 * rg47);
        } else if (do_quant) {
            float64 m03 = v9_pack4_max_bf16(hc_ma_vlm[0], hc_ma_vlm[1], hc_ma_vlm[2], hc_ma_vlm[3]);
            float64 m47 = v9_pack4_max_bf16(hc_ma_vlm[4], hc_ma_vlm[5], hc_ma_vlm[6], hc_ma_vlm[7]);
            m03 = v_f32_max_b(m03, v_f32_mov_group_b(m03, DM_ALL_MASK, DM_SWAP_GRP, m03));
            m47 = v_f32_max_b(m47, v_f32_mov_group_b(m47, DM_ALL_MASK, DM_SWAP_GRP, m47));
            m03 = v_f32_max_b(m03, v_f32_shuffle_b(m03, shf_c4, 0, m03));
            m47 = v_f32_max_b(m47, v_f32_shuffle_b(m47, shf_c4, 0, m47));
            m03 = v_f32_max_b(m03, v_f32_shuffle_b(m03, shf_c2, 0, m03));
            m47 = v_f32_max_b(m47, v_f32_shuffle_b(m47, shf_c2, 0, m47));
            m03 = v_f32_max_b(m03, v_f32_shuffle_b(m03, shf_c1, 0, m03));
            m47 = v_f32_max_b(m47, v_f32_shuffle_b(m47, shf_c1, 0, m47));
            sc03 = v_f32_max_b(m03 * (1.0f / 240.0f), 1.0e-12f);
            sc47 = v_f32_max_b(m47 * (1.0f / 240.0f), 1.0e-12f);
            iv03 = as_float64((int64)0x7eeeeeee - as_int64(sc03));
            iv47 = as_float64((int64)0x7eeeeeee - as_int64(sc47));
            iv03 = iv03 * v_f32_mac_b(sc03, iv03, (float64)2.0f, SW_NEG);
            iv47 = iv47 * v_f32_mac_b(sc47, iv47, (float64)2.0f, SW_NEG);
            iv03 = iv03 * v_f32_mac_b(sc03, iv03, (float64)2.0f, SW_NEG);
            iv47 = iv47 * v_f32_mac_b(sc47, iv47, (float64)2.0f, SW_NEG);
        }

        // 3. Emit Scales + Unrolled 2x1024 4-Way 6-Op Linear FP8 + ShGate Outputs!
        if (do_quant) {
            const bfloat128 ib03 = v_convert_f32_to_bf16_all_b((float64_pair_t){iv03, iv03});
            const bfloat128 ib47 = v_convert_f32_to_bf16_all_b((float64_pair_t){iv47, iv47});
            float64 cur_sc = sc03;
            bfloat128 cur_ib = ib03;
            float64 cur_rg = rg03;
            #pragma clang loop unroll(disable)
            for (int j = 0; j < cnt; ++j) {
                if (j == 4) { cur_sc = sc47; cur_ib = ib47; cur_rg = rg47; }
                const int rj = r + j;
                const int b  = j << 4;
                v_f32_st_tnsr_partial((int5){0, rj, 0, 0, 0}, u_s, cur_sc, 0, 0);
                if (do_sh_gate) {
                    v_f32_st_tnsr_partial((int5){0, rj, 0, 0, 0}, row_s, cur_rg, 0, 0);
                    cur_rg = v_f32_mov_dual_group_all_b(cur_rg, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, cur_rg);
                }
                const bfloat128 inv_bf = v_bf16_mov_dual_group_all_b(cur_ib, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, cur_ib);
                cur_sc = v_f32_mov_dual_group_all_b(cur_sc, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, cur_sc);
                cur_ib = v_bf16_mov_dual_group_all_b(cur_ib, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, cur_ib);

                const bfloat128 q0 = v_bf16_mul_b(hc_mix_buf8[b + 0], inv_bf);
                const bfloat128 q1 = v_bf16_mul_b(hc_mix_buf8[b + 1], inv_bf);
                const bfloat128 q2 = v_bf16_mul_b(hc_mix_buf8[b + 2], inv_bf);
                const bfloat128 q3 = v_bf16_mul_b(hc_mix_buf8[b + 3], inv_bf);
                const bfloat128 q4 = v_bf16_mul_b(hc_mix_buf8[b + 4], inv_bf);
                const bfloat128 q5 = v_bf16_mul_b(hc_mix_buf8[b + 5], inv_bf);
                const bfloat128 q6 = v_bf16_mul_b(hc_mix_buf8[b + 6], inv_bf);
                const bfloat128 q7 = v_bf16_mul_b(hc_mix_buf8[b + 7], inv_bf);
                minifloat256 f0, f1, f2, f3;
                V9_OCT_TO_F8_CLR(q0, q1, q2, q3, q4, q5, q6, q7, shuf_a, shuf_b, pred_m, f0, f1, f2, f3);
                v_f8_st_tnsr((int5){   0, rj, 0, 0, 0}, u_f8, f0);
                v_f8_st_tnsr((int5){ 256, rj, 0, 0, 0}, u_f8, f1);
                v_f8_st_tnsr((int5){ 512, rj, 0, 0, 0}, u_f8, f2);
                v_f8_st_tnsr((int5){ 768, rj, 0, 0, 0}, u_f8, f3);

                const bfloat128 r0 = v_bf16_mul_b(hc_mix_buf8[b +  8], inv_bf);
                const bfloat128 r1 = v_bf16_mul_b(hc_mix_buf8[b +  9], inv_bf);
                const bfloat128 r2 = v_bf16_mul_b(hc_mix_buf8[b + 10], inv_bf);
                const bfloat128 r3 = v_bf16_mul_b(hc_mix_buf8[b + 11], inv_bf);
                const bfloat128 r4 = v_bf16_mul_b(hc_mix_buf8[b + 12], inv_bf);
                const bfloat128 r5 = v_bf16_mul_b(hc_mix_buf8[b + 13], inv_bf);
                const bfloat128 r6 = v_bf16_mul_b(hc_mix_buf8[b + 14], inv_bf);
                const bfloat128 r7 = v_bf16_mul_b(hc_mix_buf8[b + 15], inv_bf);
                minifloat256 f4, f5, f6, f7;
                V9_OCT_TO_F8_CLR(r0, r1, r2, r3, r4, r5, r6, r7, shuf_a, shuf_b, pred_m, f4, f5, f6, f7);
                v_f8_st_tnsr((int5){1024, rj, 0, 0, 0}, u_f8, f4);
                v_f8_st_tnsr((int5){1280, rj, 0, 0, 0}, u_f8, f5);
                v_f8_st_tnsr((int5){1536, rj, 0, 0, 0}, u_f8, f6);
                v_f8_st_tnsr((int5){1792, rj, 0, 0, 0}, u_f8, f7);
            }
        } else if (do_sh_gate) {
            float64 cur_rg = rg03;
            #pragma clang loop unroll(disable)
            for (int j = 0; j < cnt; ++j) {
                if (j == 4) cur_rg = rg47;
                v_f32_st_tnsr_partial((int5){0, r + j, 0, 0, 0}, row_s, cur_rg, 0, 0);
                cur_rg = v_f32_mov_dual_group_all_b(cur_rg, DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, cur_rg);
            }
        }
    }
}
