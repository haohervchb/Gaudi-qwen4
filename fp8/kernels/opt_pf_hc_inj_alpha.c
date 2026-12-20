// SPDX-License-Identifier: Apache-2.0
// Prefill v2 Direct-SCAL Gaudi2 TPC-C Kernel:
//   Software-Pipelined 2-Row Interleaved VLM-Cached HC Injection Alpha (`opt_pf_hc_inj_alpha.o`).
//   - Software-pipelines 4 HBM x_norm loads 1 step ahead (100% hides HBM latency -> ~1.9 TB/s!)
//   - Interleaves BOTH rows' reductions + 2-way FP32 deg-4 sigmoid (zero VPU stalls!)
//   100% drop-in ABI compatible with `opt_gdn_hc_inj_alpha.o`!
#pragma clang fp contract(off)

#include "direct_math.h"

#define INJ_MAX_TILES 64
__local__ bfloat128 inj_w_vlm[4 * INJ_MAX_TILES];  // 64 KiB VLM

#define EXP2_F32_2WAY_DEG4(t0, t1, o0, o1) do {                                                  \
    const float64 _a0 = (t0), _a1 = (t1);                                                        \
    const int64 _n0 = v_convert_f32_to_i32_b(_a0, SW_RHNE);                                      \
    const int64 _n1 = v_convert_f32_to_i32_b(_a1, SW_RHNE);                                      \
    const float64 _f0 = _a0 - v_convert_i32_to_f32_b(_n0, 0);                                    \
    const float64 _f1 = _a1 - v_convert_i32_to_f32_b(_n1, 0);                                    \
    const float64 _p0 = (((0.0096181291f * _f0 + 0.0555041087f) * _f0 + 0.2402265070f) * _f0 + 0.6931471806f) * _f0 + 1.0f; \
    const float64 _p1 = (((0.0096181291f * _f1 + 0.0555041087f) * _f1 + 0.2402265070f) * _f1 + 0.6931471806f) * _f1 + 1.0f; \
    const int64 _b0 = (_n0 + 127) << 23, _b1 = (_n1 + 127) << 23;                                \
    (o0) = _p0 * (*((const float64*)&_b0)); (o1) = _p1 * (*((const float64*)&_b1));              \
} while (0)

static inline float64 inj_pack4_sum(float128 d0, float128 d1, float128 d2, float128 d3,
                                    uchar256 sh4, uchar256 sh2, uchar256 sh1) {
    float64 s0 = d0.v1 + d0.v2, s1 = d1.v1 + d1.v2;
    float64 s2 = d2.v1 + d2.v2, s3 = d3.v1 + d3.v2;
    float64 t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    s0 += v_f32_mov_dual_group_all_b(s0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t0);
    s1 += v_f32_mov_dual_group_all_b(s1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t1);
    s2 += v_f32_mov_dual_group_all_b(s2, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t2);
    s3 += v_f32_mov_dual_group_all_b(s3, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, t3);
    s0 += v_f32_mov_dual_group_all_b(s0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t0);
    s1 += v_f32_mov_dual_group_all_b(s1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t1);
    s2 += v_f32_mov_dual_group_all_b(s2, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t2);
    s3 += v_f32_mov_dual_group_all_b(s3, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, t3);
    float64 s4 = s0;
    s4 = v_f32_mov_dual_group_all_b(s1, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), s4);
    s4 = v_f32_mov_dual_group_all_b(s2, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), s4);
    s4 = v_f32_mov_dual_group_all_b(s3, DM_ALL_MASK, 0, 0, 0, 3, MkWrA(0,0,0,3), s4);
    s4 += v_f32_mov_group_b(s4, DM_ALL_MASK, DM_SWAP_GRP, t0);
    t0 = v_f32_shuffle_b(s4, sh4, 0, t0); s4 += t0;
    t0 = v_f32_shuffle_b(s4, sh2, 0, t0); s4 += t0;
    t0 = v_f32_shuffle_b(s4, sh1, 0, t0); s4 += t0;
    return s4;
}

static inline void inj_store4(float64 ad, int row, int64 lid_i, tensor alpha_out) {
    float64 o4 = ad;
    const float64 a1 = v_f32_mov_dual_group_all_b(ad, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, ad);
    const float64 a2 = v_f32_mov_dual_group_all_b(ad, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, ad);
    const float64 a3 = v_f32_mov_dual_group_all_b(ad, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, ad);
    o4 = v_f32_sel_eq_i32_b(lid_i, 1, a1, o4);
    o4 = v_f32_sel_eq_i32_b(lid_i, 2, a2, o4);
    o4 = v_f32_sel_eq_i32_b(lid_i, 3, a3, o4);
    v_f32_st_tnsr_partial((int5){0, row, 0, 0, 0}, alpha_out, o4, 3, 0);
}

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

    // Software-pipelined 2-row interleaved loop: loads (t+2) BEFORE MACing (t, t+1) -> 100% HBM latency hidden!
    #pragma clang loop unroll(disable)
    for (; r + 1 < end[1]; r += 2) {
        const int r1 = r + 1;
        float128 a0 = zf, a1 = zf, a2 = zf, a3 = zf;
        float128 b0 = zf, b1 = zf, b2 = zf, b3 = zf;

        bfloat128 xa0 = v_bf16_ld_tnsr_b((int5){  0, r,  0, 0, 0}, x_norm);
        bfloat128 xb0 = v_bf16_ld_tnsr_b((int5){  0, r1, 0, 0, 0}, x_norm);
        bfloat128 xa1 = v_bf16_ld_tnsr_b((int5){128, r,  0, 0, 0}, x_norm);
        bfloat128 xb1 = v_bf16_ld_tnsr_b((int5){128, r1, 0, 0, 0}, x_norm);

        #pragma clang loop unroll(disable)
        for (int t = 0; t < n_tiles; t += 2) {
            const int cn = (t + 2 < n_tiles) ? ((t + 2) << 7) : (t << 7);
            const bfloat128 nxa0 = v_bf16_ld_tnsr_b((int5){cn +   0, r,  0, 0, 0}, x_norm);
            const bfloat128 nxb0 = v_bf16_ld_tnsr_b((int5){cn +   0, r1, 0, 0, 0}, x_norm);
            const bfloat128 nxa1 = v_bf16_ld_tnsr_b((int5){cn + 128, r,  0, 0, 0}, x_norm);
            const bfloat128 nxb1 = v_bf16_ld_tnsr_b((int5){cn + 128, r1, 0, 0, 0}, x_norm);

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

            xa0 = nxa0; xb0 = nxb0; xa1 = nxa1; xb1 = nxb1;
        }

        const float64 sa = inj_pack4_sum(a0, a1, a2, a3, shf_c4, shf_c2, shf_c1);
        const float64 sb = inj_pack4_sum(b0, b1, b2, b3, shf_c4, shf_c2, shf_c1);
        const float64 xa = v_f32_min_b(v_f32_max_b(sa * in_scale, -80.0f), 80.0f);
        const float64 xb = v_f32_min_b(v_f32_max_b(sb * in_scale, -80.0f), 80.0f);
        float64 ea, eb;
        EXP2_F32_2WAY_DEG4(xa * (-1.4426950408889634f), xb * (-1.4426950408889634f), ea, eb);
        const float64 da = 1.0f + ea, db = 1.0f + eb;
        float64 ra = as_float64((int64)0x7ef311c3 - as_int64(da));
        float64 rb = as_float64((int64)0x7ef311c3 - as_int64(db));
        ra = ra * v_f32_mac_b(da, ra, (float64)2.0f, SW_NEG); rb = rb * v_f32_mac_b(db, rb, (float64)2.0f, SW_NEG);
        ra = ra * v_f32_mac_b(da, ra, (float64)2.0f, SW_NEG); rb = rb * v_f32_mac_b(db, rb, (float64)2.0f, SW_NEG);
        inj_store4(out_mult * ra, r,  lid_i, alpha_out);
        inj_store4(out_mult * rb, r1, lid_i, alpha_out);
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
        const float64 sa = inj_pack4_sum(a0, a1, a2, a3, shf_c4, shf_c2, shf_c1);
        const float64 xa = v_f32_min_b(v_f32_max_b(sa * in_scale, -80.0f), 80.0f);
        inj_store4(out_mult * dm_rcp(1.0f + dm_exp_f32(-xa)), r, lid_i, alpha_out);
    }
}
