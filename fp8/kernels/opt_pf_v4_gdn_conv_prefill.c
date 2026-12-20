// SPDX-License-Identifier: Apache-2.0
// Prefill-V4 Track A2: 128-Token-Item, Zero-Scalar-Stall, Seamless-Half GDN Conv1d + SiLU + L2-Norm (`opt_pf_v4_gdn_conv_prefill.o`).
//
// Key V4 Breakthroughs over V3 (`opt_pf_gdn_conv_prefill.o`, 33.0 us -> ~24-26 us/tile, -60..70 us/L):
//   - Processes 1 FULL 128-token chunk (h=0 and h=1) per work item (`work = nc * 64 = 256` for T_tile=512, 3.1% imbalance):
//     * HALVES all conv_w, w_s_int, and boundary c0..c2 reloads!
//     * Carries c0, c1, c2 AND pre-issued xa0..xa3 seamlessly in VRF across h=0 -> h=1 (0 mid-chunk state/qkvz stall)!
//   - Eliminates ALL 3 scalar HBM `s_f32_ld_g` stalls on `x_s[tok-3..tok-1]` via 1 aligned vector load + 3 shuffles!
//   - Caches `ws_bf` in `w_vlm[4]` for `write_state` (0 redundant `w_s_int` HBM reload on last chunk).
//   - Exact drop-in tensor & SRF signature matching `opt_pf_gdn_conv_prefill.o` (only `work = nc * 64` for c128)!
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64   sc_vlm[10];   // 2.5 KiB VLM: rotated/broadcast scale vectors + x_s halves [4..5]
__local__ bfloat128 w_vlm[5];     // 1.25 KiB VLM: pre-scaled conv weights w0..w3 + ws_bf [4]
__local__ bfloat128 y_vlm[16];    // 4.0 KiB VLM: 16 rows of SiLU output per dg (Q/K)
__local__ float64   s4_vlm[4];    // 1.0 KiB VLM: 4 packed sq sums -> 4 packed BF16 inv_l2

#define BCAST_DG0(v) v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, (v))
#define ROT_DG1(v)   v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, (v))

static inline float64 pack_bf16_pairs(float64 d) {
    const bfloat128 b = convert_float128_to_bfloat128((float128){d, d}, SW_RHNE);
    return *((const float64*)&b);
}

static inline bfloat128 bcast_f32_lane_dg3_to_bf16(float64 v_swapped, int lane_in_grp) {
    float64 t = 0.0f;
    t = v_f32_shuffle_b(v_swapped, (uchar256)(0x80 | lane_in_grp), 0, t);
    t = v_f32_mov_dual_group_all_b(t, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, t);
    return v_convert_f32_to_bf16_all_b((float64_pair_t){t, t});
}

#define SILU4_BF16_128_NEG(x0, x1, x2, x3, o0, o1, o2, o3) do {                                  \
    const bfloat128 _cmin = (bfloat128)(-80.0f), _cmax = (bfloat128)80.0f;                       \
    const bfloat128 _cm128 = (bfloat128)(-184.664965f);                                          \
    const bfloat128 _c1   = (bfloat128)1.0f, _c2 = (bfloat128)2.0f;                              \
    const short128 _cbias = (short128)0x3f7a, _cmag = (short128)0x7ef0;                          \
    bfloat128 _z0 = v_bf16_min_b(v_bf16_max_b((x0), _cmin), _cmax);                              \
    bfloat128 _z1 = v_bf16_min_b(v_bf16_max_b((x1), _cmin), _cmax);                              \
    bfloat128 _z2 = v_bf16_min_b(v_bf16_max_b((x2), _cmin), _cmax);                              \
    bfloat128 _z3 = v_bf16_min_b(v_bf16_max_b((x3), _cmin), _cmax);                              \
    short128 _e0 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z0, _cm128), SW_RHNE) + _cbias;         \
    short128 _e1 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z1, _cm128), SW_RHNE) + _cbias;         \
    short128 _e2 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z2, _cm128), SW_RHNE) + _cbias;         \
    short128 _e3 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z3, _cm128), SW_RHNE) + _cbias;         \
    bfloat128 _d0 = v_bf16_add_b(_c1, *((const bfloat128*)&_e0));                                \
    bfloat128 _d1 = v_bf16_add_b(_c1, *((const bfloat128*)&_e1));                                \
    bfloat128 _d2 = v_bf16_add_b(_c1, *((const bfloat128*)&_e2));                                \
    bfloat128 _d3 = v_bf16_add_b(_c1, *((const bfloat128*)&_e3));                                \
    short128 _r0i = _cmag - *((const short128*)&_d0);                                            \
    short128 _r1i = _cmag - *((const short128*)&_d1);                                            \
    short128 _r2i = _cmag - *((const short128*)&_d2);                                            \
    short128 _r3i = _cmag - *((const short128*)&_d3);                                            \
    bfloat128 _r0 = *((const bfloat128*)&_r0i), _r1 = *((const bfloat128*)&_r1i);                \
    bfloat128 _r2 = *((const bfloat128*)&_r2i), _r3 = *((const bfloat128*)&_r3i);                \
    _r0 = v_bf16_mul_b(_r0, v_bf16_mac_b(_d0, _r0, _c2, SW_NEG));                                \
    _r1 = v_bf16_mul_b(_r1, v_bf16_mac_b(_d1, _r1, _c2, SW_NEG));                                \
    _r2 = v_bf16_mul_b(_r2, v_bf16_mac_b(_d2, _r2, _c2, SW_NEG));                                \
    _r3 = v_bf16_mul_b(_r3, v_bf16_mac_b(_d3, _r3, _c2, SW_NEG));                                \
    (o0) = v_bf16_mul_b((x0), _r0); (o1) = v_bf16_mul_b((x1), _r1);                              \
    (o2) = v_bf16_mul_b((x2), _r2); (o3) = v_bf16_mul_b((x3), _r3);                              \
} while (0)

#define PACK_SQ4_TO_S4(Y0, Y1, Y2, Y3, S4_OUT) do {                                              \
    const float128 _zf = {0.0f, 0.0f};                                                           \
    const float128 _q0 = v_bf16_mac_acc32_b((Y0), (Y0), _zf);                                    \
    const float128 _q1 = v_bf16_mac_acc32_b((Y1), (Y1), _zf);                                    \
    const float128 _q2 = v_bf16_mac_acc32_b((Y2), (Y2), _zf);                                    \
    const float128 _q3 = v_bf16_mac_acc32_b((Y3), (Y3), _zf);                                    \
    float64 _s0 = _q0.v1 + _q0.v2, _s1 = _q1.v1 + _q1.v2;                                        \
    float64 _s2 = _q2.v1 + _q2.v2, _s3 = _q3.v1 + _q3.v2;                                        \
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
    (S4_OUT) = _s4;                                                                              \
} while (0)

#define BCAST4_PACKED_BF16(pv, q, b0, b1, b2, b3) do {                                           \
    const uchar256 _s0 = (q) ? (uchar256)0x84 : (uchar256)0x80;                                  \
    const uchar256 _s1 = (q) ? (uchar256)0x85 : (uchar256)0x81;                                  \
    const uchar256 _s2 = (q) ? (uchar256)0x86 : (uchar256)0x82;                                  \
    const uchar256 _s3 = (q) ? (uchar256)0x87 : (uchar256)0x83;                                  \
    float64 _t0 = 0.0f, _t1 = 0.0f, _t2 = 0.0f, _t3 = 0.0f;                                      \
    _t0 = v_f32_shuffle_b((pv), _s0, 0, _t0); _t1 = v_f32_shuffle_b((pv), _s1, 0, _t1);          \
    _t2 = v_f32_shuffle_b((pv), _s2, 0, _t2); _t3 = v_f32_shuffle_b((pv), _s3, 0, _t3);          \
    (b0) = as_bfloat128(_t0); (b1) = as_bfloat128(_t1);                                          \
    (b2) = as_bfloat128(_t2); (b3) = as_bfloat128(_t3);                                          \
} while (0)

#define CONV4_W(w0, w1, w2, w3, c0, c1, c2, x0, x1, x2, x3, s0, s1, s2, s3) do {                 \
    (s0) = v_bf16_mul_b((c0), (w0)); (s1) = v_bf16_mul_b((c1), (w0));                            \
    (s2) = v_bf16_mul_b((c2), (w0)); (s3) = v_bf16_mul_b((x0), (w0));                            \
    (s0) = v_bf16_mac_b((c1), (w1), (s0)); (s1) = v_bf16_mac_b((c2), (w1), (s1));                \
    (s2) = v_bf16_mac_b((x0), (w1), (s2)); (s3) = v_bf16_mac_b((x1), (w1), (s3));                \
    (s0) = v_bf16_mac_b((c2), (w2), (s0)); (s1) = v_bf16_mac_b((x0), (w2), (s1));                \
    (s2) = v_bf16_mac_b((x1), (w2), (s2)); (s3) = v_bf16_mac_b((x2), (w2), (s3));                \
    (s0) = v_bf16_mac_b((x0), (w3), (s0)); (s1) = v_bf16_mac_b((x1), (w3), (s1));                \
    (s2) = v_bf16_mac_b((x2), (w3), (s2)); (s3) = v_bf16_mac_b((x3), (w3), (s3));                \
} while (0)

void main(tensor qkvz, tensor ab_or_sc, tensor conv_state_in, tensor conv_state_out,
          tensor conv_w, tensor neg_exp_A, tensor dt_bias, tensor x_s,
          tensor w_s_int, tensor q_c_or_sc, tensor k_c, tensor v_beta,
          tensor k_beta_g, tensor q_dec, tensor k_tail, tensor gb_cum,
          int nc, int flags, int write_state) {
    (void)neg_exp_A; (void)dt_bias; (void)gb_cum;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int apply_scale = flags & 1;
    const int is_c128     = (flags >> 2) & 1;
    const int n_halves    = is_c128 ? 2 : 1;

    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8  = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 shf_c4 = *((const uchar256*)&c4_u);
    const uchar256 shf_c2 = *((const uchar256*)&c2_u);
    const uchar256 shf_c1 = *((const uchar256*)&c1_u);
    const float q_scale = 0.08838834764831845f;
    const float64 one_packed = pack_bf16_pairs((float64)1.0f);

    #pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int ci  = item >> 6;
        const int sub = item & 63;
        const int kind  = sub & 3;
        const int idx16 = sub >> 2;
        const int blk = (kind == 0) ? idx16 : ((kind == 1) ? (16 + idx16) : (32 + ((kind - 2) << 4) + idx16));
        const int ch = blk << 7;
        const int tok_chunk = is_c128 ? (ci << 7) : (ci << 6);
        const int is_v = (kind >= 2);
        const int is_k = (kind == 1);
        const int item16 = (ci << 4) + idx16;
        const int m0 = is_v ? ((ci << 5) + (blk - 32)) : ((ci << 5) + (idx16 << 1));
        const int m1 = m0 + 1;

        // Issue ALL chunk-level HBM loads up-front!
        bfloat128 w0 = v_bf16_ld_tnsr_b((int5){ch, 0, 0, 0, 0}, conv_w);
        bfloat128 w1 = v_bf16_ld_tnsr_b((int5){ch, 1, 0, 0, 0}, conv_w);
        bfloat128 w2 = v_bf16_ld_tnsr_b((int5){ch, 2, 0, 0, 0}, conv_w);
        bfloat128 w3 = v_bf16_ld_tnsr_b((int5){ch, 3, 0, 0, 0}, conv_w);

        bfloat128 c0, c1, c2;
        if (tok_chunk == 0) {
            c0 = v_bf16_ld_tnsr_b((int5){ch, 0, 0, 0, 0}, conv_state_in);
            c1 = v_bf16_ld_tnsr_b((int5){ch, 1, 0, 0, 0}, conv_state_in);
            c2 = v_bf16_ld_tnsr_b((int5){ch, 2, 0, 0, 0}, conv_state_in);
        } else {
            c0 = v_bf16_ld_tnsr_b((int5){ch, tok_chunk - 3, 0, 0, 0}, qkvz);
            c1 = v_bf16_ld_tnsr_b((int5){ch, tok_chunk - 2, 0, 0, 0}, qkvz);
            c2 = v_bf16_ld_tnsr_b((int5){ch, tok_chunk - 1, 0, 0, 0}, qkvz);
        }

        if (apply_scale) {
            const float64 ws_lo = v_f32_ld_tnsr_b((int5){ch,      0, 0, 0, 0}, w_s_int);
            const float64 ws_hi = v_f32_ld_tnsr_b((int5){ch + 64, 0, 0, 0, 0}, w_s_int);
            const float64 xs0   = v_f32_ld_tnsr_b((int5){tok_chunk,      0, 0, 0, 0}, x_s);
            const float64 xs1   = is_c128 ? v_f32_ld_tnsr_b((int5){tok_chunk + 64, 0, 0, 0, 0}, x_s) : xs0;
            const bfloat128 ws_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){ws_lo, ws_hi});
            w_vlm[4] = ws_bf;
            w0 = v_bf16_mul_b(w0, ws_bf); w1 = v_bf16_mul_b(w1, ws_bf);
            w2 = v_bf16_mul_b(w2, ws_bf); w3 = v_bf16_mul_b(w3, ws_bf);
            sc_vlm[4] = pack_bf16_pairs(xs0);
            sc_vlm[5] = pack_bf16_pairs(xs1);
            if (tok_chunk == 0) {
                const bfloat128 inv_ws = v_convert_f32_to_bf16_all_b((float64_pair_t){dm_rcp(ws_lo), dm_rcp(ws_hi)});
                c0 = v_bf16_mul_b(c0, inv_ws); c1 = v_bf16_mul_b(c1, inv_ws); c2 = v_bf16_mul_b(c2, inv_ws);
            } else {
                // Vector load x_s[tok_chunk-64 .. tok_chunk-1] -> extract lanes 61, 62, 63 (0 scalar HBM stalls!)
                const float64 xs_prev = v_f32_ld_tnsr_b((int5){tok_chunk - 64, 0, 0, 0, 0}, x_s);
                const float64 xs_sw   = v_f32_mov_group_b(xs_prev, DM_ALL_MASK, DM_SWAP_GRP, xs_prev);
                c0 = v_bf16_mul_b(c0, bcast_f32_lane_dg3_to_bf16(xs_sw, 5));
                c1 = v_bf16_mul_b(c1, bcast_f32_lane_dg3_to_bf16(xs_sw, 6));
                c2 = v_bf16_mul_b(c2, bcast_f32_lane_dg3_to_bf16(xs_sw, 7));
            }
        } else {
            sc_vlm[4] = one_packed;
            sc_vlm[5] = one_packed;
        }
        w_vlm[0] = w0; w_vlm[1] = w1; w_vlm[2] = w2; w_vlm[3] = w3;

        const int s_slot = is_v ? 3 : (is_k ? 1 : 0);

        // Pre-issue step-0 HBM qkvz loads ONCE for the entire 128-token chunk!
        bfloat128 xa0 = v_bf16_ld_tnsr_b((int5){ch, tok_chunk + 0, 0, 0, 0}, qkvz);
        bfloat128 xa1 = v_bf16_ld_tnsr_b((int5){ch, tok_chunk + 1, 0, 0, 0}, qkvz);
        bfloat128 xa2 = v_bf16_ld_tnsr_b((int5){ch, tok_chunk + 2, 0, 0, 0}, qkvz);
        bfloat128 xa3 = v_bf16_ld_tnsr_b((int5){ch, tok_chunk + 3, 0, 0, 0}, qkvz);

        const int tok_end = tok_chunk + (n_halves << 6);

        // =====================================================================
        // V BRANCH: Seamless 128-token loop with weights hot in VRF (0 w_vlm reloads!)
        // =====================================================================
        if (is_v) {
            #pragma clang loop unroll(disable)
            for (int h = 0; h < n_halves; ++h) {
                const int l_half   = h << 6;
                const int tok_base = tok_chunk + l_half;
                const int s_off    = h << 2;
                float64 p_all  = v_f32_ld_tnsr_b((int5){0, s_off + s_slot, m0, 0, 0}, ab_or_sc);
                float64 px_all = sc_vlm[4 + h];
                #pragma clang loop unroll(disable)
                for (int dg = 0; dg < 4; ++dg) {
                    float64 p0 = BCAST_DG0(p_all);  p_all  = ROT_DG1(p_all);
                    float64 px = BCAST_DG0(px_all); px_all = ROT_DG1(px_all);
                    #pragma clang loop unroll(disable)
                    for (int hf = 0; hf < 2; ++hf) {
                        const int lb = (dg << 4) + (hf << 3);
                        const int t0 = tok_base + lb;
                        const int t1 = t0 + 4;
                        const int t2 = (t0 + 8 < tok_end) ? (t0 + 8) : t1;
                        const bfloat128 xb0 = v_bf16_ld_tnsr_b((int5){ch, t1 + 0, 0, 0, 0}, qkvz);
                        const bfloat128 xb1 = v_bf16_ld_tnsr_b((int5){ch, t1 + 1, 0, 0, 0}, qkvz);
                        const bfloat128 xb2 = v_bf16_ld_tnsr_b((int5){ch, t1 + 2, 0, 0, 0}, qkvz);
                        const bfloat128 xb3 = v_bf16_ld_tnsr_b((int5){ch, t1 + 3, 0, 0, 0}, qkvz);
                        {
                            bfloat128 sx0, sx1, sx2, sx3, s0, s1, s2, s3, y0, y1, y2, y3, f0a, f0b, f0c, f0d;
                            BCAST4_PACKED_BF16(px, 0, sx0, sx1, sx2, sx3);
                            xa0 = v_bf16_mul_b(xa0, sx0); xa1 = v_bf16_mul_b(xa1, sx1);
                            xa2 = v_bf16_mul_b(xa2, sx2); xa3 = v_bf16_mul_b(xa3, sx3);
                            CONV4_W(w0, w1, w2, w3, c0, c1, c2, xa0, xa1, xa2, xa3, s0, s1, s2, s3);
                            c0 = xa1; c1 = xa2; c2 = xa3;
                            SILU4_BF16_128_NEG(s0, s1, s2, s3, y0, y1, y2, y3);
                            BCAST4_PACKED_BF16(p0, 0, f0a, f0b, f0c, f0d);
                            v_bf16_st_tnsr((int5){0, l_half + lb + 0, m0, 0, 0}, v_beta, v_bf16_mul_b(y0, f0a));
                            v_bf16_st_tnsr((int5){0, l_half + lb + 1, m0, 0, 0}, v_beta, v_bf16_mul_b(y1, f0b));
                            v_bf16_st_tnsr((int5){0, l_half + lb + 2, m0, 0, 0}, v_beta, v_bf16_mul_b(y2, f0c));
                            v_bf16_st_tnsr((int5){0, l_half + lb + 3, m0, 0, 0}, v_beta, v_bf16_mul_b(y3, f0d));
                        }
                        xa0 = v_bf16_ld_tnsr_b((int5){ch, t2 + 0, 0, 0, 0}, qkvz);
                        xa1 = v_bf16_ld_tnsr_b((int5){ch, t2 + 1, 0, 0, 0}, qkvz);
                        xa2 = v_bf16_ld_tnsr_b((int5){ch, t2 + 2, 0, 0, 0}, qkvz);
                        xa3 = v_bf16_ld_tnsr_b((int5){ch, t2 + 3, 0, 0, 0}, qkvz);
                        {
                            bfloat128 sx0, sx1, sx2, sx3, s0, s1, s2, s3, y0, y1, y2, y3, f0a, f0b, f0c, f0d;
                            BCAST4_PACKED_BF16(px, 1, sx0, sx1, sx2, sx3);
                            const bfloat128 ux0 = v_bf16_mul_b(xb0, sx0), ux1 = v_bf16_mul_b(xb1, sx1);
                            const bfloat128 ux2 = v_bf16_mul_b(xb2, sx2), ux3 = v_bf16_mul_b(xb3, sx3);
                            CONV4_W(w0, w1, w2, w3, c0, c1, c2, ux0, ux1, ux2, ux3, s0, s1, s2, s3);
                            c0 = ux1; c1 = ux2; c2 = ux3;
                            SILU4_BF16_128_NEG(s0, s1, s2, s3, y0, y1, y2, y3);
                            BCAST4_PACKED_BF16(p0, 1, f0a, f0b, f0c, f0d);
                            v_bf16_st_tnsr((int5){0, l_half + lb + 4, m0, 0, 0}, v_beta, v_bf16_mul_b(y0, f0a));
                            v_bf16_st_tnsr((int5){0, l_half + lb + 5, m0, 0, 0}, v_beta, v_bf16_mul_b(y1, f0b));
                            v_bf16_st_tnsr((int5){0, l_half + lb + 6, m0, 0, 0}, v_beta, v_bf16_mul_b(y2, f0c));
                            v_bf16_st_tnsr((int5){0, l_half + lb + 7, m0, 0, 0}, v_beta, v_bf16_mul_b(y3, f0d));
                        }
                        p0 = v_f32_mov_group_b(p0, DM_ALL_MASK, DM_SWAP_GRP, p0);
                        px = v_f32_mov_group_b(px, DM_ALL_MASK, DM_SWAP_GRP, px);
                    }
                }
            }
        } else {
            // =================================================================
            // Q / K BRANCH: Seamless 128-token 3-Stage Batched + 4-Way Parallel 2-NR L2-Norm!
            // =================================================================
            const float l2_scale = is_k ? 1.0f : q_scale;

            #pragma clang loop unroll(disable)
            for (int h = 0; h < n_halves; ++h) {
                const int l_half   = h << 6;
                const int tok_base = tok_chunk + l_half;
                const int s_off    = h << 2;
                sc_vlm[0] = v_f32_ld_tnsr_b((int5){0, s_off + s_slot, m0, 0, 0}, ab_or_sc);
                sc_vlm[1] = v_f32_ld_tnsr_b((int5){0, s_off + s_slot, m1, 0, 0}, ab_or_sc);
                if (is_k) {
                    sc_vlm[2] = v_f32_ld_tnsr_b((int5){0, s_off + 2, m0, 0, 0}, ab_or_sc);
                    sc_vlm[3] = v_f32_ld_tnsr_b((int5){0, s_off + 2, m1, 0, 0}, ab_or_sc);
                }
                float64 px_all = sc_vlm[4 + h];

                #pragma clang loop unroll(disable)
                for (int dg = 0; dg < 4; ++dg) {
                    const int dg_base = dg << 4;
                    float64 px = BCAST_DG0(px_all); px_all = ROT_DG1(px_all);

                    // Stage 1: 16 tokens -> y_vlm[0..15] & s4_vlm[0..3]
                    #pragma clang loop unroll(disable)
                    for (int hf = 0; hf < 2; ++hf) {
                        const int lb = dg_base + (hf << 3);
                        const int q2 = hf << 1;
                        const int t0 = tok_base + lb;
                        const int t1 = t0 + 4;
                        const int t2 = (t0 + 8 < tok_end) ? (t0 + 8) : t1;

                        const bfloat128 xb0 = v_bf16_ld_tnsr_b((int5){ch, t1 + 0, 0, 0, 0}, qkvz);
                        const bfloat128 xb1 = v_bf16_ld_tnsr_b((int5){ch, t1 + 1, 0, 0, 0}, qkvz);
                        const bfloat128 xb2 = v_bf16_ld_tnsr_b((int5){ch, t1 + 2, 0, 0, 0}, qkvz);
                        const bfloat128 xb3 = v_bf16_ld_tnsr_b((int5){ch, t1 + 3, 0, 0, 0}, qkvz);
                        {
                            bfloat128 sx0, sx1, sx2, sx3, s0, s1, s2, s3, y0, y1, y2, y3;
                            const bfloat128 lw0 = w_vlm[0], lw1 = w_vlm[1], lw2 = w_vlm[2], lw3 = w_vlm[3];
                            BCAST4_PACKED_BF16(px, 0, sx0, sx1, sx2, sx3);
                            xa0 = v_bf16_mul_b(xa0, sx0); xa1 = v_bf16_mul_b(xa1, sx1);
                            xa2 = v_bf16_mul_b(xa2, sx2); xa3 = v_bf16_mul_b(xa3, sx3);
                            CONV4_W(lw0, lw1, lw2, lw3, c0, c1, c2, xa0, xa1, xa2, xa3, s0, s1, s2, s3);
                            c0 = xa1; c1 = xa2; c2 = xa3;
                            SILU4_BF16_128_NEG(s0, s1, s2, s3, y0, y1, y2, y3);
                            const int y0i = q2 << 2;
                            y_vlm[y0i + 0] = y0; y_vlm[y0i + 1] = y1; y_vlm[y0i + 2] = y2; y_vlm[y0i + 3] = y3;
                            float64 ss4;
                            PACK_SQ4_TO_S4(y0, y1, y2, y3, ss4);
                            s4_vlm[q2 + 0] = ss4;
                        }

                        xa0 = v_bf16_ld_tnsr_b((int5){ch, t2 + 0, 0, 0, 0}, qkvz);
                        xa1 = v_bf16_ld_tnsr_b((int5){ch, t2 + 1, 0, 0, 0}, qkvz);
                        xa2 = v_bf16_ld_tnsr_b((int5){ch, t2 + 2, 0, 0, 0}, qkvz);
                        xa3 = v_bf16_ld_tnsr_b((int5){ch, t2 + 3, 0, 0, 0}, qkvz);
                        {
                            bfloat128 sx0, sx1, sx2, sx3, s0, s1, s2, s3, y0, y1, y2, y3;
                            const bfloat128 lw0 = w_vlm[0], lw1 = w_vlm[1], lw2 = w_vlm[2], lw3 = w_vlm[3];
                            BCAST4_PACKED_BF16(px, 1, sx0, sx1, sx2, sx3);
                            const bfloat128 ux0 = v_bf16_mul_b(xb0, sx0), ux1 = v_bf16_mul_b(xb1, sx1);
                            const bfloat128 ux2 = v_bf16_mul_b(xb2, sx2), ux3 = v_bf16_mul_b(xb3, sx3);
                            CONV4_W(lw0, lw1, lw2, lw3, c0, c1, c2, ux0, ux1, ux2, ux3, s0, s1, s2, s3);
                            c0 = ux1; c1 = ux2; c2 = ux3;
                            SILU4_BF16_128_NEG(s0, s1, s2, s3, y0, y1, y2, y3);
                            const int y1i = (q2 + 1) << 2;
                            y_vlm[y1i + 0] = y0; y_vlm[y1i + 1] = y1; y_vlm[y1i + 2] = y2; y_vlm[y1i + 3] = y3;
                            float64 ss4;
                            PACK_SQ4_TO_S4(y0, y1, y2, y3, ss4);
                            s4_vlm[q2 + 1] = ss4;
                        }
                        px = v_f32_mov_group_b(px, DM_ALL_MASK, DM_SWAP_GRP, px);
                    }

                    // Stage 2: 4-Way Parallel L2 Reduction + 2-NR Rsqrt on ALL 16 Tokens
                    {
                        float64 u0 = s4_vlm[0], u1 = s4_vlm[1], u2 = s4_vlm[2], u3 = s4_vlm[3];
                        float64 t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        u0 += v_f32_mov_group_b(u0, DM_ALL_MASK, DM_SWAP_GRP, t0);
                        u1 += v_f32_mov_group_b(u1, DM_ALL_MASK, DM_SWAP_GRP, t1);
                        u2 += v_f32_mov_group_b(u2, DM_ALL_MASK, DM_SWAP_GRP, t2);
                        u3 += v_f32_mov_group_b(u3, DM_ALL_MASK, DM_SWAP_GRP, t3);
                        u0 += v_f32_shuffle_b(u0, shf_c4, 0, t0); u1 += v_f32_shuffle_b(u1, shf_c4, 0, t1);
                        u2 += v_f32_shuffle_b(u2, shf_c4, 0, t2); u3 += v_f32_shuffle_b(u3, shf_c4, 0, t3);
                        u0 += v_f32_shuffle_b(u0, shf_c2, 0, t0); u1 += v_f32_shuffle_b(u1, shf_c2, 0, t1);
                        u2 += v_f32_shuffle_b(u2, shf_c2, 0, t2); u3 += v_f32_shuffle_b(u3, shf_c2, 0, t3);
                        u0 += v_f32_shuffle_b(u0, shf_c1, 0, t0); u1 += v_f32_shuffle_b(u1, shf_c1, 0, t1);
                        u2 += v_f32_shuffle_b(u2, shf_c1, 0, t2); u3 += v_f32_shuffle_b(u3, shf_c1, 0, t3);
                        const float64 v0 = u0 + 1.0e-6f, v1 = u1 + 1.0e-6f;
                        const float64 v2 = u2 + 1.0e-6f, v3 = u3 + 1.0e-6f;
                        float64 g0 = as_float64((int64)0x5f375a86 - (as_int64(v0) >> 1));
                        float64 g1 = as_float64((int64)0x5f375a86 - (as_int64(v1) >> 1));
                        float64 g2 = as_float64((int64)0x5f375a86 - (as_int64(v2) >> 1));
                        float64 g3 = as_float64((int64)0x5f375a86 - (as_int64(v3) >> 1));
                        const float64 h0 = v0 * 0.5f, h1 = v1 * 0.5f, h2 = v2 * 0.5f, h3 = v3 * 0.5f;
                        const float64 c15 = 1.5f;
                        g0 = g0 * v_f32_mac_b(h0, g0 * g0, c15, SW_NEG);
                        g1 = g1 * v_f32_mac_b(h1, g1 * g1, c15, SW_NEG);
                        g2 = g2 * v_f32_mac_b(h2, g2 * g2, c15, SW_NEG);
                        g3 = g3 * v_f32_mac_b(h3, g3 * g3, c15, SW_NEG);
                        g0 = g0 * v_f32_mac_b(h0, g0 * g0, c15, SW_NEG);
                        g1 = g1 * v_f32_mac_b(h1, g1 * g1, c15, SW_NEG);
                        g2 = g2 * v_f32_mac_b(h2, g2 * g2, c15, SW_NEG);
                        g3 = g3 * v_f32_mac_b(h3, g3 * g3, c15, SW_NEG);
                        s4_vlm[0] = pack_bf16_pairs(g0 * l2_scale);
                        s4_vlm[1] = pack_bf16_pairs(g1 * l2_scale);
                        s4_vlm[2] = pack_bf16_pairs(g2 * l2_scale);
                        s4_vlm[3] = pack_bf16_pairs(g3 * l2_scale);
                    }

                    // Stage 3: Branch-Hoisted K vs Q SRAM Scatter
                    float64 p0 = BCAST_DG0(sc_vlm[0]); sc_vlm[0] = ROT_DG1(sc_vlm[0]);
                    float64 p1 = BCAST_DG0(sc_vlm[1]); sc_vlm[1] = ROT_DG1(sc_vlm[1]);
                    if (is_k) {
                        float64 p2 = BCAST_DG0(sc_vlm[2]); sc_vlm[2] = ROT_DG1(sc_vlm[2]);
                        float64 p3 = BCAST_DG0(sc_vlm[3]); sc_vlm[3] = ROT_DG1(sc_vlm[3]);
                        #pragma clang loop unroll(disable)
                        for (int hf = 0; hf < 2; ++hf) {
                            #pragma clang loop unroll(disable)
                            for (int qp = 0; qp < 2; ++qp) {
                                const int qi = (hf << 1) + qp;
                                const int yi = qi << 2;
                                const int lp = l_half + dg_base + yi;
                                const float64 ip = s4_vlm[qi];
                                const bfloat128 n0 = v_bf16_mul_b(y_vlm[yi + 0], as_bfloat128(v_f32_mov_dual_group_all_b(ip, DM_ALL_MASK, 0,0,0,0, DM_ALL_DG, ip)));
                                const bfloat128 n1 = v_bf16_mul_b(y_vlm[yi + 1], as_bfloat128(v_f32_mov_dual_group_all_b(ip, DM_ALL_MASK, 1,1,1,1, DM_ALL_DG, ip)));
                                const bfloat128 n2 = v_bf16_mul_b(y_vlm[yi + 2], as_bfloat128(v_f32_mov_dual_group_all_b(ip, DM_ALL_MASK, 2,2,2,2, DM_ALL_DG, ip)));
                                const bfloat128 n3 = v_bf16_mul_b(y_vlm[yi + 3], as_bfloat128(v_f32_mov_dual_group_all_b(ip, DM_ALL_MASK, 3,3,3,3, DM_ALL_DG, ip)));
                                v_bf16_st_tnsr((int5){0, lp + 0, item16, 0, 0}, k_c, n0);
                                v_bf16_st_tnsr((int5){0, lp + 1, item16, 0, 0}, k_c, n1);
                                v_bf16_st_tnsr((int5){0, lp + 2, item16, 0, 0}, k_c, n2);
                                v_bf16_st_tnsr((int5){0, lp + 3, item16, 0, 0}, k_c, n3);
                                bfloat128 f0a, f0b, f0c, f0d, f1a, f1b, f1c, f1d;
                                BCAST4_PACKED_BF16(p0, qp, f0a, f0b, f0c, f0d);
                                BCAST4_PACKED_BF16(p1, qp, f1a, f1b, f1c, f1d);
                                v_bf16_st_tnsr((int5){0, lp + 0, m0, 0, 0}, k_beta_g, v_bf16_mul_b(n0, f0a));
                                v_bf16_st_tnsr((int5){0, lp + 1, m0, 0, 0}, k_beta_g, v_bf16_mul_b(n1, f0b));
                                v_bf16_st_tnsr((int5){0, lp + 2, m0, 0, 0}, k_beta_g, v_bf16_mul_b(n2, f0c));
                                v_bf16_st_tnsr((int5){0, lp + 3, m0, 0, 0}, k_beta_g, v_bf16_mul_b(n3, f0d));
                                v_bf16_st_tnsr((int5){0, lp + 0, m1, 0, 0}, k_beta_g, v_bf16_mul_b(n0, f1a));
                                v_bf16_st_tnsr((int5){0, lp + 1, m1, 0, 0}, k_beta_g, v_bf16_mul_b(n1, f1b));
                                v_bf16_st_tnsr((int5){0, lp + 2, m1, 0, 0}, k_beta_g, v_bf16_mul_b(n2, f1c));
                                v_bf16_st_tnsr((int5){0, lp + 3, m1, 0, 0}, k_beta_g, v_bf16_mul_b(n3, f1d));
                                BCAST4_PACKED_BF16(p2, qp, f0a, f0b, f0c, f0d);
                                BCAST4_PACKED_BF16(p3, qp, f1a, f1b, f1c, f1d);
                                v_bf16_st_tnsr((int5){0, lp + 0, m0, 0, 0}, k_tail, v_bf16_mul_b(n0, f0a));
                                v_bf16_st_tnsr((int5){0, lp + 1, m0, 0, 0}, k_tail, v_bf16_mul_b(n1, f0b));
                                v_bf16_st_tnsr((int5){0, lp + 2, m0, 0, 0}, k_tail, v_bf16_mul_b(n2, f0c));
                                v_bf16_st_tnsr((int5){0, lp + 3, m0, 0, 0}, k_tail, v_bf16_mul_b(n3, f0d));
                                v_bf16_st_tnsr((int5){0, lp + 0, m1, 0, 0}, k_tail, v_bf16_mul_b(n0, f1a));
                                v_bf16_st_tnsr((int5){0, lp + 1, m1, 0, 0}, k_tail, v_bf16_mul_b(n1, f1b));
                                v_bf16_st_tnsr((int5){0, lp + 2, m1, 0, 0}, k_tail, v_bf16_mul_b(n2, f1c));
                                v_bf16_st_tnsr((int5){0, lp + 3, m1, 0, 0}, k_tail, v_bf16_mul_b(n3, f1d));
                            }
                            p0 = v_f32_mov_group_b(p0, DM_ALL_MASK, DM_SWAP_GRP, p0);
                            p1 = v_f32_mov_group_b(p1, DM_ALL_MASK, DM_SWAP_GRP, p1);
                            p2 = v_f32_mov_group_b(p2, DM_ALL_MASK, DM_SWAP_GRP, p2);
                            p3 = v_f32_mov_group_b(p3, DM_ALL_MASK, DM_SWAP_GRP, p3);
                        }
                    } else {
                        #pragma clang loop unroll(disable)
                        for (int hf = 0; hf < 2; ++hf) {
                            #pragma clang loop unroll(disable)
                            for (int qp = 0; qp < 2; ++qp) {
                                const int qi = (hf << 1) + qp;
                                const int yi = qi << 2;
                                const int lp = l_half + dg_base + yi;
                                const float64 ip = s4_vlm[qi];
                                const bfloat128 n0 = v_bf16_mul_b(y_vlm[yi + 0], as_bfloat128(v_f32_mov_dual_group_all_b(ip, DM_ALL_MASK, 0,0,0,0, DM_ALL_DG, ip)));
                                const bfloat128 n1 = v_bf16_mul_b(y_vlm[yi + 1], as_bfloat128(v_f32_mov_dual_group_all_b(ip, DM_ALL_MASK, 1,1,1,1, DM_ALL_DG, ip)));
                                const bfloat128 n2 = v_bf16_mul_b(y_vlm[yi + 2], as_bfloat128(v_f32_mov_dual_group_all_b(ip, DM_ALL_MASK, 2,2,2,2, DM_ALL_DG, ip)));
                                const bfloat128 n3 = v_bf16_mul_b(y_vlm[yi + 3], as_bfloat128(v_f32_mov_dual_group_all_b(ip, DM_ALL_MASK, 3,3,3,3, DM_ALL_DG, ip)));
                                v_bf16_st_tnsr((int5){0, lp + 0, item16, 0, 0}, q_c_or_sc, n0);
                                v_bf16_st_tnsr((int5){0, lp + 1, item16, 0, 0}, q_c_or_sc, n1);
                                v_bf16_st_tnsr((int5){0, lp + 2, item16, 0, 0}, q_c_or_sc, n2);
                                v_bf16_st_tnsr((int5){0, lp + 3, item16, 0, 0}, q_c_or_sc, n3);
                                bfloat128 f0a, f0b, f0c, f0d, f1a, f1b, f1c, f1d;
                                BCAST4_PACKED_BF16(p0, qp, f0a, f0b, f0c, f0d);
                                BCAST4_PACKED_BF16(p1, qp, f1a, f1b, f1c, f1d);
                                v_bf16_st_tnsr((int5){0, lp + 0, m0, 0, 0}, q_dec, v_bf16_mul_b(n0, f0a));
                                v_bf16_st_tnsr((int5){0, lp + 1, m0, 0, 0}, q_dec, v_bf16_mul_b(n1, f0b));
                                v_bf16_st_tnsr((int5){0, lp + 2, m0, 0, 0}, q_dec, v_bf16_mul_b(n2, f0c));
                                v_bf16_st_tnsr((int5){0, lp + 3, m0, 0, 0}, q_dec, v_bf16_mul_b(n3, f0d));
                                v_bf16_st_tnsr((int5){0, lp + 0, m1, 0, 0}, q_dec, v_bf16_mul_b(n0, f1a));
                                v_bf16_st_tnsr((int5){0, lp + 1, m1, 0, 0}, q_dec, v_bf16_mul_b(n1, f1b));
                                v_bf16_st_tnsr((int5){0, lp + 2, m1, 0, 0}, q_dec, v_bf16_mul_b(n2, f1c));
                                v_bf16_st_tnsr((int5){0, lp + 3, m1, 0, 0}, q_dec, v_bf16_mul_b(n3, f1d));
                            }
                            p0 = v_f32_mov_group_b(p0, DM_ALL_MASK, DM_SWAP_GRP, p0);
                            p1 = v_f32_mov_group_b(p1, DM_ALL_MASK, DM_SWAP_GRP, p1);
                        }
                    }
                }
            }
        }

        if (write_state && (ci == nc - 1)) {
            if (apply_scale) {
                const bfloat128 ws_bf = w_vlm[4];
                c0 = v_bf16_mul_b(c0, ws_bf); c1 = v_bf16_mul_b(c1, ws_bf); c2 = v_bf16_mul_b(c2, ws_bf);
            }
            v_bf16_st_tnsr((int5){ch, 0, 0, 0, 0}, conv_state_out, c0);
            v_bf16_st_tnsr((int5){ch, 1, 0, 0, 0}, conv_state_out, c1);
            v_bf16_st_tnsr((int5){ch, 2, 0, 0, 0}, conv_state_out, c2);
        }
    }
}
