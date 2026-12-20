// SPDX-License-Identifier: Apache-2.0
// Phase 6A R&D (v2): 2-Row Interleaved VLM-Cached HC Injection Alpha!
// Processes 2 rows (r0, r1) simultaneously -> halves VLM weight reads & doubles HBM ld_tnsr ILP!
// Target: < 30 us (< 39 us MME hc_up -> 100% hidden in BOTH HC1 and HC2!).
// ABI: 100% identical to qwen4_hc_inj_alpha.c!
#pragma clang fp contract(off)

#include "direct_math.h"

#define INJ_MAX_TILES 64
__local__ bfloat128 inj_w_vlm[4 * INJ_MAX_TILES];  // 64 KiB VLM

#define INJ_REDUCE_AND_STORE(D0, D1, D2, D3, ROW, SH4, SH2, SH1, LID_I, IN_SC, OUT_M, OUT_T) do { \
    float64 _s0 = (D0).v1 + (D0).v2, _s1 = (D1).v1 + (D1).v2;                                    \
    float64 _s2 = (D2).v1 + (D2).v2, _s3 = (D3).v1 + (D3).v2;                                    \
    float64 _t0 = 0.0f, _t1 = 0.0f, _t2 = 0.0f, _t3 = 0.0f;                                      \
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
    _t0 = v_f32_shuffle_b(_s4, (SH4), 0, _t0); _s4 += _t0;                                       \
    _t0 = v_f32_shuffle_b(_s4, (SH2), 0, _t0); _s4 += _t0;                                       \
    _t0 = v_f32_shuffle_b(_s4, (SH1), 0, _t0); _s4 += _t0;                                       \
    const float64 _xc = v_f32_min_b(v_f32_max_b(_s4 * (IN_SC), -80.0f), 80.0f);                  \
    const float64 _ad = (OUT_M) * dm_rcp(1.0f + dm_exp_f32(-_xc));                               \
    float64 _o4 = _ad;                                                                           \
    const float64 _a1 = v_f32_mov_dual_group_all_b(_ad, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, _ad);\
    const float64 _a2 = v_f32_mov_dual_group_all_b(_ad, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, _ad);\
    const float64 _a3 = v_f32_mov_dual_group_all_b(_ad, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, _ad);\
    _o4 = v_f32_sel_eq_i32_b((LID_I), 1, _a1, _o4);                                              \
    _o4 = v_f32_sel_eq_i32_b((LID_I), 2, _a2, _o4);                                              \
    _o4 = v_f32_sel_eq_i32_b((LID_I), 3, _a3, _o4);                                              \
    v_f32_st_tnsr_partial((int5){0, (ROW), 0, 0, 0}, (OUT_T), _o4, 3, 0);                        \
} while (0)

void main(tensor x_norm, tensor w_inj, tensor alpha_out, float in_scale, float out_mult) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int D = get_dim_size(x_norm, 0);
    const int n_tiles = D >> 7;
    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8 = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 shf_c4 = *((const uchar256*)&c4_u);
    const uchar256 shf_c2 = *((const uchar256*)&c2_u);
    const uchar256 shf_c1 = *((const uchar256*)&c1_u);

    #pragma clang loop unroll(disable)
    for (int t = 0; t < n_tiles; ++t) {
        const int col = t << 7;
        const int base = t << 2;
        inj_w_vlm[base + 0] = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, w_inj);
        inj_w_vlm[base + 1] = v_bf16_ld_tnsr_b((int5){col, 1, 0, 0, 0}, w_inj);
        inj_w_vlm[base + 2] = v_bf16_ld_tnsr_b((int5){col, 2, 0, 0, 0}, w_inj);
        inj_w_vlm[base + 3] = v_bf16_ld_tnsr_b((int5){col, 3, 0, 0, 0}, w_inj);
    }

    const float128 zf = {0.0f, 0.0f};
    const int64 lid_i = (int64)lid;
    int r = start[1];

    // 2-row interleaved loop: 4 concurrent HBM ld_tnsr + shared VLM weights -> ~2x HBM throughput!
    #pragma clang loop unroll(disable)
    for (; r + 1 < end[1]; r += 2) {
        const int r1 = r + 1;
        float128 a0 = zf, a1 = zf, a2 = zf, a3 = zf;
        float128 b0 = zf, b1 = zf, b2 = zf, b3 = zf;

        #pragma clang loop unroll(disable)
        for (int t = 0; t < n_tiles; t += 2) {
            const int c0 = t << 7;
            const int c1 = c0 + 128;
            const bfloat128 xa0 = v_bf16_ld_tnsr_b((int5){c0, r,  0, 0, 0}, x_norm);
            const bfloat128 xb0 = v_bf16_ld_tnsr_b((int5){c0, r1, 0, 0, 0}, x_norm);
            const bfloat128 xa1 = v_bf16_ld_tnsr_b((int5){c1, r,  0, 0, 0}, x_norm);
            const bfloat128 xb1 = v_bf16_ld_tnsr_b((int5){c1, r1, 0, 0, 0}, x_norm);

            const int base0 = t << 2;
            const bfloat128 w00 = inj_w_vlm[base0 + 0], w01 = inj_w_vlm[base0 + 1];
            const bfloat128 w02 = inj_w_vlm[base0 + 2], w03 = inj_w_vlm[base0 + 3];
            a0 = v_bf16_mac_acc32_b(xa0, w00, a0, (e_no_negation) << 1);
            b0 = v_bf16_mac_acc32_b(xb0, w00, b0, (e_no_negation) << 1);
            a1 = v_bf16_mac_acc32_b(xa0, w01, a1, (e_no_negation) << 1);
            b1 = v_bf16_mac_acc32_b(xb0, w01, b1, (e_no_negation) << 1);
            a2 = v_bf16_mac_acc32_b(xa0, w02, a2, (e_no_negation) << 1);
            b2 = v_bf16_mac_acc32_b(xb0, w02, b2, (e_no_negation) << 1);
            a3 = v_bf16_mac_acc32_b(xa0, w03, a3, (e_no_negation) << 1);
            b3 = v_bf16_mac_acc32_b(xb0, w03, b3, (e_no_negation) << 1);

            const int base1 = base0 + 4;
            const bfloat128 w10 = inj_w_vlm[base1 + 0], w11 = inj_w_vlm[base1 + 1];
            const bfloat128 w12 = inj_w_vlm[base1 + 2], w13 = inj_w_vlm[base1 + 3];
            a0 = v_bf16_mac_acc32_b(xa1, w10, a0, (e_no_negation) << 1);
            b0 = v_bf16_mac_acc32_b(xb1, w10, b0, (e_no_negation) << 1);
            a1 = v_bf16_mac_acc32_b(xa1, w11, a1, (e_no_negation) << 1);
            b1 = v_bf16_mac_acc32_b(xb1, w11, b1, (e_no_negation) << 1);
            a2 = v_bf16_mac_acc32_b(xa1, w12, a2, (e_no_negation) << 1);
            b2 = v_bf16_mac_acc32_b(xb1, w12, b2, (e_no_negation) << 1);
            a3 = v_bf16_mac_acc32_b(xa1, w13, a3, (e_no_negation) << 1);
            b3 = v_bf16_mac_acc32_b(xb1, w13, b3, (e_no_negation) << 1);
        }

        INJ_REDUCE_AND_STORE(a0, a1, a2, a3, r,  shf_c4, shf_c2, shf_c1, lid_i, in_scale, out_mult, alpha_out);
        INJ_REDUCE_AND_STORE(b0, b1, b2, b3, r1, shf_c4, shf_c2, shf_c1, lid_i, in_scale, out_mult, alpha_out);
    }

    if (r < end[1]) {
        float128 a0 = zf, a1 = zf, a2 = zf, a3 = zf;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < n_tiles; ++t) {
            const bfloat128 x = v_bf16_ld_tnsr_b((int5){t << 7, r, 0, 0, 0}, x_norm);
            const int base = t << 2;
            a0 = v_bf16_mac_acc32_b(x, inj_w_vlm[base + 0], a0, (e_no_negation) << 1);
            a1 = v_bf16_mac_acc32_b(x, inj_w_vlm[base + 1], a1, (e_no_negation) << 1);
            a2 = v_bf16_mac_acc32_b(x, inj_w_vlm[base + 2], a2, (e_no_negation) << 1);
            a3 = v_bf16_mac_acc32_b(x, inj_w_vlm[base + 3], a3, (e_no_negation) << 1);
        }
        INJ_REDUCE_AND_STORE(a0, a1, a2, a3, r, shf_c4, shf_c2, shf_c1, lid_i, in_scale, out_mult, alpha_out);
    }
}
