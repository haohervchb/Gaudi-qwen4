// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Zero-Cost Masked GDN Prefill ab_cum (`opt_pf_gdn_ab_cum.o`).
//
// Identical fast-path to `opt_gdn_ab_cum.c`, plus SRF 2 (`valid_len_plus1`):
//   - valid_len_plus1 <= 0: unpadded full tile (0 overhead!).
//   - valid_len_plus1 == k + 1 (k >= 0): masks `g_t = 0.0f` and `beta_t = 0.0f` for all `t >= k`
//     inside this tile BEFORE cumsum, making DeltaNet state `S` transition an exact identity
//     `S_t = exp(0) * S_{t-1} + 0 = S_{t-1}` across padded positions (eliminates `fixup_padded_gdn_state()`!).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 ab_vlm[8];  // 2 KiB VLM

static inline float64 pack_bf16_pairs(float64 d) {
    const bfloat128 b = convert_float128_to_bfloat128((float128){d, d}, SW_RHNE);
    return *((const float64*)&b);
}

static inline float64 dm_lane_bcast32(float64 v, int k) {
    const float64 front = (k & 8) ? v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v) : v;
    const float64 s = v_f32_shuffle_b(front, (uchar256)(0x80 | (k & 7)), 0, front);
    return (k & 16) ? v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, s)
                    : v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, s);
}

static inline float64 dm_lane63_bcast(float64 v) {
    const float64 sw = v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    const float64 s = v_f32_shuffle_b(sw, (uchar256)(0x80 | 7), 0, sw);
    return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, s);
}

#define EXP2_F32_2WAY_DEG4(t0, t1, o0, o1) do {                                                  \
    const float64 _a0 = (t0), _a1 = (t1);                                                        \
    const int64 _n0 = v_convert_f32_to_i32_b(_a0, SW_RHNE);                                      \
    const int64 _n1 = v_convert_f32_to_i32_b(_a1, SW_RHNE);                                      \
    const float64 _f0 = _a0 - v_convert_i32_to_f32_b(_n0, 0);                                    \
    const float64 _f1 = _a1 - v_convert_i32_to_f32_b(_n1, 0);                                    \
    const float64 _p0 = (((0.0096181291f * _f0 + 0.0555041087f) * _f0 + 0.2402265070f) * _f0 + 0.6931471806f) * _f0 + 1.0f; \
    const float64 _p1 = (((0.0096181291f * _f1 + 0.0555041087f) * _f1 + 0.2402265070f) * _f1 + 0.6931471806f) * _f1 + 1.0f; \
    const int64 _b0 = (_n0 + 127) << 23, _b1 = (_n1 + 127) << 23;                                \
    (o0) = _p0 * (*((const float64*)&_b0));                                                      \
    (o1) = _p1 * (*((const float64*)&_b1));                                                      \
} while (0)

#define CUMSUM64_2WAY(v0, v1, lane, sh1, sh2, sh4, l8_i) do {                                    \
    float64 _lo0 = (v0), _lo1 = (v1);                                                            \
    float64 _hi0 = v_f32_mov_group_b(_lo0, DM_ALL_MASK, DM_SWAP_GRP, _lo0);                      \
    float64 _hi1 = v_f32_mov_group_b(_lo1, DM_ALL_MASK, DM_SWAP_GRP, _lo1);                      \
    _lo0 += v_f32_sel_geq_i32_b((l8_i), 1, v_f32_shuffle_b(_lo0, (sh1), 0, _lo0), 0.0f);         \
    _hi0 += v_f32_sel_geq_i32_b((l8_i), 1, v_f32_shuffle_b(_hi0, (sh1), 0, _hi0), 0.0f);         \
    _lo1 += v_f32_sel_geq_i32_b((l8_i), 1, v_f32_shuffle_b(_lo1, (sh1), 0, _lo1), 0.0f);         \
    _hi1 += v_f32_sel_geq_i32_b((l8_i), 1, v_f32_shuffle_b(_hi1, (sh1), 0, _hi1), 0.0f);         \
    _lo0 += v_f32_sel_geq_i32_b((l8_i), 2, v_f32_shuffle_b(_lo0, (sh2), 0, _lo0), 0.0f);         \
    _hi0 += v_f32_sel_geq_i32_b((l8_i), 2, v_f32_shuffle_b(_hi0, (sh2), 0, _hi0), 0.0f);         \
    _lo1 += v_f32_sel_geq_i32_b((l8_i), 2, v_f32_shuffle_b(_lo1, (sh2), 0, _lo1), 0.0f);         \
    _hi1 += v_f32_sel_geq_i32_b((l8_i), 2, v_f32_shuffle_b(_hi1, (sh2), 0, _hi1), 0.0f);         \
    _lo0 += v_f32_sel_geq_i32_b((l8_i), 4, v_f32_shuffle_b(_lo0, (sh4), 0, _lo0), 0.0f);         \
    _hi0 += v_f32_sel_geq_i32_b((l8_i), 4, v_f32_shuffle_b(_hi0, (sh4), 0, _hi0), 0.0f);         \
    _lo1 += v_f32_sel_geq_i32_b((l8_i), 4, v_f32_shuffle_b(_lo1, (sh4), 0, _lo1), 0.0f);         \
    _hi1 += v_f32_sel_geq_i32_b((l8_i), 4, v_f32_shuffle_b(_hi1, (sh4), 0, _hi1), 0.0f);         \
    _hi0 += v_f32_shuffle_b(_lo0, (uchar256)(0x80 | 7), 0, _lo0);                                \
    _hi1 += v_f32_shuffle_b(_lo1, (uchar256)(0x80 | 7), 0, _lo1);                                \
    const float64 _dt0 = v_f32_shuffle_b(_hi0, (uchar256)(0x80 | 7), 0, _hi0);                   \
    const float64 _dt1 = v_f32_shuffle_b(_hi1, (uchar256)(0x80 | 7), 0, _hi1);                   \
    const float64 _hu0 = v_f32_mov_group_b(_hi0, DM_ALL_MASK, DM_SWAP_GRP, _hi0);                \
    const float64 _hu1 = v_f32_mov_group_b(_hi1, DM_ALL_MASK, DM_SWAP_GRP, _hi1);                \
    const int64 _l8b = (lane) & 8;                                                               \
    (v0) = v_f32_sel_eq_i32_b(_l8b, 8, _hu0, _lo0);                                              \
    (v1) = v_f32_sel_eq_i32_b(_l8b, 8, _hu1, _lo1);                                              \
    const float64 _s0a = v_f32_mov_dual_group_all_b(_dt0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, _dt0); \
    const float64 _s1a = v_f32_mov_dual_group_all_b(_dt0, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, _dt0); \
    const float64 _s2a = v_f32_mov_dual_group_all_b(_dt0, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, _dt0); \
    const float64 _s0b = v_f32_mov_dual_group_all_b(_dt1, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, _dt1); \
    const float64 _s1b = v_f32_mov_dual_group_all_b(_dt1, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, _dt1); \
    const float64 _s2b = v_f32_mov_dual_group_all_b(_dt1, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, _dt1); \
    (v0) += v_f32_sel_geq_i32_b((lane), 16, _s0a, 0.0f);                                         \
    (v1) += v_f32_sel_geq_i32_b((lane), 16, _s0b, 0.0f);                                         \
    (v0) += v_f32_sel_geq_i32_b((lane), 32, _s1a, 0.0f);                                         \
    (v1) += v_f32_sel_geq_i32_b((lane), 32, _s1b, 0.0f);                                         \
    (v0) += v_f32_sel_geq_i32_b((lane), 48, _s2a, 0.0f);                                         \
    (v1) += v_f32_sel_geq_i32_b((lane), 48, _s2b, 0.0f);                                         \
} while (0)

void main(tensor qkvz, tensor ab_or_sc, tensor conv_state_in, tensor conv_state_out,
          tensor conv_w, tensor neg_exp_A, tensor dt_bias, tensor x_s,
          tensor w_s_int, tensor q_c_or_sc, tensor k_c, tensor v_beta,
          tensor k_beta_g, tensor q_dec, tensor k_tail, tensor gb_cum,
          int nc, int flags, int valid_len_plus1) {
    (void)qkvz; (void)conv_state_in; (void)conv_state_out; (void)conv_w;
    (void)x_s; (void)w_s_int; (void)k_c; (void)v_beta; (void)k_beta_g; (void)q_dec; (void)k_tail;
    (void)nc;

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int is_c128  = (flags >> 2) & 1;
    const int n_halves = is_c128 ? 2 : 1;
    const int has_mask = (valid_len_plus1 > 0);
    const int valid_len = has_mask ? (valid_len_plus1 - 1) : 0;

    const uint64 lid = read_lane_id_4b_b();
    const int64 lane = (int64)lid;
    const uint64 l8 = lid & 7u;
    const int64 l8_i = (int64)l8;
    const uint64 s1_u = (((l8 - 1u) & 7u) | 0x80u) * 0x01010101u;
    const uint64 s2_u = (((l8 - 2u) & 7u) | 0x80u) * 0x01010101u;
    const uint64 s4_u = (((l8 - 4u) & 7u) | 0x80u) * 0x01010101u;
    const uchar256 sh1 = *((const uchar256*)&s1_u);
    const uchar256 sh2 = *((const uchar256*)&s2_u);
    const uchar256 sh4 = *((const uchar256*)&s4_u);

    const float64 neg_a_all = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, neg_exp_A);
    const float64 dt_b_all  = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, dt_bias);

    #pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int ci = item >> 4;
        const int hk = item & 15;
        const int hv0 = hk << 1;
        const int m0 = (ci << 5) + hv0;
        const int tok_chunk = is_c128 ? (ci << 7) : (ci << 6);
        const int ab_hi = (hk >> 3) & 1;
        const uchar256 shf_hk = (uchar256)(0x80 | (hk & 7));
        const float64 na0 = dm_lane_bcast32(neg_a_all, hv0), na1 = dm_lane_bcast32(neg_a_all, hv0 + 1);
        const float64 db0 = dm_lane_bcast32(dt_b_all,  hv0), db1 = dm_lane_bcast32(dt_b_all,  hv0 + 1);

        float64 gc_prev0 = 0.0f, gc_prev1 = 0.0f;
        #pragma clang loop unroll(disable)
        for (int h = 0; h < n_halves; ++h) {
            const int tok_base = tok_chunk + (h << 6);
            float64 a0_v = 0.0f, a1_v = 0.0f, b0_v = 0.0f, b1_v = 0.0f;
            float64 ta0 = 0.0f, ta1 = 0.0f, tb0 = 0.0f, tb1 = 0.0f;
            bfloat128 r0 = v_bf16_ld_tnsr_b((int5){0, tok_base + 0, 0, 0, 0}, ab_or_sc);
            bfloat128 r1 = v_bf16_ld_tnsr_b((int5){0, tok_base + 1, 0, 0, 0}, ab_or_sc);
            bfloat128 r2 = v_bf16_ld_tnsr_b((int5){0, tok_base + 2, 0, 0, 0}, ab_or_sc);
            bfloat128 r3 = v_bf16_ld_tnsr_b((int5){0, tok_base + 3, 0, 0, 0}, ab_or_sc);
            #pragma clang loop unroll(disable)
            for (int l = 0; l < 64; l += 4) {
                const int ln = (l < 60) ? (l + 4) : l;
                const bfloat128 nr0 = v_bf16_ld_tnsr_b((int5){0, tok_base + ln + 0, 0, 0, 0}, ab_or_sc);
                const bfloat128 nr1 = v_bf16_ld_tnsr_b((int5){0, tok_base + ln + 1, 0, 0, 0}, ab_or_sc);
                const bfloat128 nr2 = v_bf16_ld_tnsr_b((int5){0, tok_base + ln + 2, 0, 0, 0}, ab_or_sc);
                const bfloat128 nr3 = v_bf16_ld_tnsr_b((int5){0, tok_base + ln + 3, 0, 0, 0}, ab_or_sc);

                const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(r0);
                const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(r1);
                const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(r2);
                const float64_pair_t p3 = v_convert_bf16_to_f32_all_b(r3);
                float64 e0 = ab_hi ? v_f32_mov_group_b(p0.v1, DM_ALL_MASK, DM_SWAP_GRP, p0.v1) : p0.v1;
                float64 o0 = ab_hi ? v_f32_mov_group_b(p0.v2, DM_ALL_MASK, DM_SWAP_GRP, p0.v2) : p0.v2;
                float64 e1 = ab_hi ? v_f32_mov_group_b(p1.v1, DM_ALL_MASK, DM_SWAP_GRP, p1.v1) : p1.v1;
                float64 o1 = ab_hi ? v_f32_mov_group_b(p1.v2, DM_ALL_MASK, DM_SWAP_GRP, p1.v2) : p1.v2;
                float64 e2 = ab_hi ? v_f32_mov_group_b(p2.v1, DM_ALL_MASK, DM_SWAP_GRP, p2.v1) : p2.v1;
                float64 o2 = ab_hi ? v_f32_mov_group_b(p2.v2, DM_ALL_MASK, DM_SWAP_GRP, p2.v2) : p2.v2;
                float64 e3 = ab_hi ? v_f32_mov_group_b(p3.v1, DM_ALL_MASK, DM_SWAP_GRP, p3.v1) : p3.v1;
                float64 o3 = ab_hi ? v_f32_mov_group_b(p3.v2, DM_ALL_MASK, DM_SWAP_GRP, p3.v2) : p3.v2;
                e0 = v_f32_shuffle_b(e0, shf_hk, 0, e0); o0 = v_f32_shuffle_b(o0, shf_hk, 0, o0);
                e1 = v_f32_shuffle_b(e1, shf_hk, 0, e1); o1 = v_f32_shuffle_b(o1, shf_hk, 0, o1);
                e2 = v_f32_shuffle_b(e2, shf_hk, 0, e2); o2 = v_f32_shuffle_b(o2, shf_hk, 0, o2);
                e3 = v_f32_shuffle_b(e3, shf_hk, 0, e3); o3 = v_f32_shuffle_b(o3, shf_hk, 0, o3);

                ta0 = v_f32_mov_dual_group_all_b(e0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ta0);
                ta1 = v_f32_mov_dual_group_all_b(o0, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ta1);
                tb0 = v_f32_mov_dual_group_all_b(e0, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, tb0);
                tb1 = v_f32_mov_dual_group_all_b(o0, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, tb1);
                a0_v = v_f32_sel_eq_i32_b(lane, l + 0, ta0, a0_v); a1_v = v_f32_sel_eq_i32_b(lane, l + 0, ta1, a1_v);
                b0_v = v_f32_sel_eq_i32_b(lane, l + 0, tb0, b0_v); b1_v = v_f32_sel_eq_i32_b(lane, l + 0, tb1, b1_v);

                ta0 = v_f32_mov_dual_group_all_b(e1, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ta0);
                ta1 = v_f32_mov_dual_group_all_b(o1, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ta1);
                tb0 = v_f32_mov_dual_group_all_b(e1, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, tb0);
                tb1 = v_f32_mov_dual_group_all_b(o1, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, tb1);
                a0_v = v_f32_sel_eq_i32_b(lane, l + 1, ta0, a0_v); a1_v = v_f32_sel_eq_i32_b(lane, l + 1, ta1, a1_v);
                b0_v = v_f32_sel_eq_i32_b(lane, l + 1, tb0, b0_v); b1_v = v_f32_sel_eq_i32_b(lane, l + 1, tb1, b1_v);

                ta0 = v_f32_mov_dual_group_all_b(e2, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ta0);
                ta1 = v_f32_mov_dual_group_all_b(o2, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ta1);
                tb0 = v_f32_mov_dual_group_all_b(e2, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, tb0);
                tb1 = v_f32_mov_dual_group_all_b(o2, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, tb1);
                a0_v = v_f32_sel_eq_i32_b(lane, l + 2, ta0, a0_v); a1_v = v_f32_sel_eq_i32_b(lane, l + 2, ta1, a1_v);
                b0_v = v_f32_sel_eq_i32_b(lane, l + 2, tb0, b0_v); b1_v = v_f32_sel_eq_i32_b(lane, l + 2, tb1, b1_v);

                ta0 = v_f32_mov_dual_group_all_b(e3, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ta0);
                ta1 = v_f32_mov_dual_group_all_b(o3, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ta1);
                tb0 = v_f32_mov_dual_group_all_b(e3, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, tb0);
                tb1 = v_f32_mov_dual_group_all_b(o3, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, tb1);
                a0_v = v_f32_sel_eq_i32_b(lane, l + 3, ta0, a0_v); a1_v = v_f32_sel_eq_i32_b(lane, l + 3, ta1, a1_v);
                b0_v = v_f32_sel_eq_i32_b(lane, l + 3, tb0, b0_v); b1_v = v_f32_sel_eq_i32_b(lane, l + 3, tb1, b1_v);

                r0 = nr0; r1 = nr1; r2 = nr2; r3 = nr3;
            }
            const float64 x0 = a0_v + db0, x1 = a1_v + db1;
            const float64 ax0 = v_f32_min_b(v_f32_abs_b(x0), 87.0f), ax1 = v_f32_min_b(v_f32_abs_b(x1), 87.0f);
            const float64 bc0 = v_f32_min_b(v_f32_max_b(b0_v, -87.0f), 87.0f), bc1 = v_f32_min_b(v_f32_max_b(b1_v, -87.0f), 87.0f);
            float64 u0, u1, eb0, eb1;
            EXP2_F32_2WAY_DEG4(ax0 * (-1.4426950408889634f), ax1 * (-1.4426950408889634f), u0, u1);
            EXP2_F32_2WAY_DEG4(bc0 * (-1.4426950408889634f), bc1 * (-1.4426950408889634f), eb0, eb1);
            const float64 d0 = 2.0f + u0, d1 = 2.0f + u1, db_0 = 1.0f + eb0, db_1 = 1.0f + eb1;
            float64 r0i = as_float64((int64)0x7ef311c3 - as_int64(d0));
            float64 r1i = as_float64((int64)0x7ef311c3 - as_int64(d1));
            float64 rb0 = as_float64((int64)0x7ef311c3 - as_int64(db_0));
            float64 rb1 = as_float64((int64)0x7ef311c3 - as_int64(db_1));
            r0i = r0i * (2.0f - d0 * r0i); r1i = r1i * (2.0f - d1 * r1i);
            rb0 = rb0 * (2.0f - db_0 * rb0); rb1 = rb1 * (2.0f - db_1 * rb1);
            r0i = r0i * (2.0f - d0 * r0i); r1i = r1i * (2.0f - d1 * r1i);
            rb0 = rb0 * (2.0f - db_0 * rb0); rb1 = rb1 * (2.0f - db_1 * rb1);
            const float64 t0 = u0 * r0i, t1 = u1 * r1i;
            const float64 t02 = t0 * t0, t12 = t1 * t1;
            const float64 sp0 = v_f32_max_b(x0, 0.0f) + (2.0f * t0) * (1.0f + t02 * (0.33333334f + t02 * (0.20000000f + t02 * 0.14285715f)));
            const float64 sp1 = v_f32_max_b(x1, 0.0f) + (2.0f * t1) * (1.0f + t12 * (0.33333334f + t12 * (0.20000000f + t12 * 0.14285715f)));
            float64 gc0 = na0 * sp0, gc1 = na1 * sp1;

            // Zero-cost exact padded-tail mask: g_t = 0 and beta_t = 0 for all t >= valid_len!
            if (has_mask) {
                const int64 g_tok = (int64)tok_base + lane;
                gc0 = v_f32_sel_less_i32_b(g_tok, (int64)valid_len, gc0, (float64)0.0f);
                gc1 = v_f32_sel_less_i32_b(g_tok, (int64)valid_len, gc1, (float64)0.0f);
                rb0 = v_f32_sel_less_i32_b(g_tok, (int64)valid_len, rb0, (float64)0.0f);
                rb1 = v_f32_sel_less_i32_b(g_tok, (int64)valid_len, rb1, (float64)0.0f);
            }

            CUMSUM64_2WAY(gc0, gc1, lane, sh1, sh2, sh4, l8_i);
            gc0 += gc_prev0; gc1 += gc_prev1;
            gc_prev0 = dm_lane63_bcast(gc0);
            gc_prev1 = dm_lane63_bcast(gc1);
            ab_vlm[h * 4 + 0] = gc0; ab_vlm[h * 4 + 1] = gc1;
            ab_vlm[h * 4 + 2] = rb0; ab_vlm[h * 4 + 3] = rb1;
        }
        #pragma clang loop unroll(disable)
        for (int h = 0; h < n_halves; ++h) {
            const float64 gc0 = ab_vlm[h * 4 + 0], gc1 = ab_vlm[h * 4 + 1];
            const float64 b0  = ab_vlm[h * 4 + 2], b1  = ab_vlm[h * 4 + 3];
            if (is_c128) {
                v_f32_st_tnsr((int5){0,  h, m0 + 0, 0, 0}, gb_cum, gc0);
                v_f32_st_tnsr((int5){64, h, m0 + 0, 0, 0}, gb_cum, b0);
                v_f32_st_tnsr((int5){0,  h, m0 + 1, 0, 0}, gb_cum, gc1);
                v_f32_st_tnsr((int5){64, h, m0 + 1, 0, 0}, gb_cum, b1);
            } else {
                v_f32_st_tnsr((int5){0,  m0 + 0, 0, 0, 0}, gb_cum, gc0);
                v_f32_st_tnsr((int5){64, m0 + 0, 0, 0, 0}, gb_cum, b0);
                v_f32_st_tnsr((int5){0,  m0 + 1, 0, 0, 0}, gb_cum, gc1);
                v_f32_st_tnsr((int5){64, m0 + 1, 0, 0, 0}, gb_cum, b1);
            }
            float64 ge0, ge1, gt0, gt1;
            EXP2_F32_2WAY_DEG4(v_f32_max_b(gc0, -87.0f) * 1.4426950408889634f,
                               v_f32_max_b(gc1, -87.0f) * 1.4426950408889634f, ge0, ge1);
            EXP2_F32_2WAY_DEG4(v_f32_max_b(v_f32_min_b(gc_prev0 - gc0, 0.0f), -87.0f) * 1.4426950408889634f,
                               v_f32_max_b(v_f32_min_b(gc_prev1 - gc1, 0.0f), -87.0f) * 1.4426950408889634f, gt0, gt1);
            const int s_off = h << 2;
            v_f32_st_tnsr((int5){0, s_off + 0, m0 + 0, 0, 0}, q_c_or_sc, pack_bf16_pairs(ge0));
            v_f32_st_tnsr((int5){0, s_off + 1, m0 + 0, 0, 0}, q_c_or_sc, pack_bf16_pairs(b0 * ge0));
            v_f32_st_tnsr((int5){0, s_off + 2, m0 + 0, 0, 0}, q_c_or_sc, pack_bf16_pairs(gt0));
            v_f32_st_tnsr((int5){0, s_off + 3, m0 + 0, 0, 0}, q_c_or_sc, pack_bf16_pairs(b0));
            v_f32_st_tnsr((int5){0, s_off + 0, m0 + 1, 0, 0}, q_c_or_sc, pack_bf16_pairs(ge1));
            v_f32_st_tnsr((int5){0, s_off + 1, m0 + 1, 0, 0}, q_c_or_sc, pack_bf16_pairs(b1 * ge1));
            v_f32_st_tnsr((int5){0, s_off + 2, m0 + 1, 0, 0}, q_c_or_sc, pack_bf16_pairs(gt1));
            v_f32_st_tnsr((int5){0, s_off + 3, m0 + 1, 0, 0}, q_c_or_sc, pack_bf16_pairs(b1));
        }
    }
}
