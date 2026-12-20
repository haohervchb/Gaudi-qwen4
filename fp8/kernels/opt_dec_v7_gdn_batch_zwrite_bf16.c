// SPDX-License-Identifier: Apache-2.0
// Decode V7 Kernel (L1I-Resident <32 KiB, 0-Spill, 4-Row Dual-Head HBM-Pipelined SW_L0CS):
//   Single-Launch 24-TPC Zero-Write Exact-BF16-State Batched & C=1 Speculative GDN Verify!
//
// Combines the ZERO HBM shadow write bandwidth (-240 MiB/step @ B=8, -30 MiB/step @ C=1)
// and 8x256B dual-head HBM MLP (+ SW_L0CS) of V5 WY with 100.000000% BIT-EXACT per-token
// BF16-rounded state recurrence matching T=1 `opt_dec_v2_gdn_conv_scan_bf16.c`!
//
// Tensors (15, identical ABI to `opt_dec_v3_gdn_batch_bf16.c` & `opt_dec_v5_gdn_batch_wy.c`):
//   0  qkvz           BF16 [12288, T_total]
//   1  ab             BF16 [64, T_total]
//   2  conv_state_in  BF16 [8192, 90, max_slots]
//   3  conv_state_out BF16 [8192, 90, max_slots_or_B] (unused, zero HBM writes)
//   4  conv_w         BF16 [8192, 4]
//   5  neg_exp_A      F32  [32]
//   6  dt_bias        F32  [32]
//   7  rec_state_in   BF16 [128, 128, 960, max_slots]
//   8  rec_state_out  BF16 [128, 128, 960, max_slots_or_B] (unused, zero HBM writes)
//   9  norm_w         F32  [128]
//   10 x_s            F32  [64, T_total]
//   11 w_s_int        F32  [12288]
//   12 gated_bf16     BF16 [4096, T_total]
//   13 gated_f8       F8   [4096, T_total]
//   14 slot_ids       I32  [16]
// SRFs (6): S0 eps, S1 T_slot, S2 flags (bit0=apply_scale), S3 inv_out_s, S4 gdn_layer_i, S5 B_lanes
// Grid: dim 1 = item in [0 .. B * 16) on 24 TPCs.
#pragma clang fp contract(off)

#include "direct_math.h"

// Total VLM = 73.5 KiB (6.5 KiB headroom below 80 KiB Gaudi 2 TPC VLM!)
__local__ bfloat128 g7_S0[128];   // 32.0 KiB: hv0 [K=128, V=128] BF16
__local__ bfloat128 g7_S1[128];   // 32.0 KiB: hv1 [K=128, V=128] BF16
__local__ float64   g7_QK[32];    //  8.0 KiB: [0..15]=Q(lo,hi), [16..31]=K(lo,hi)
__local__ bfloat128 g7_vc[6];     //  1.5 KiB: [0..2]=vc0..2(hv0), [3..5]=vc0..2(hv1)

#define G7_BCAST_LANE(dg, j) v_f32_shuffle_b((dg), (uchar256)(0x80 | (j)), 0, (dg))
#define G7_BCAST_DG0(v)      v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, (v))
#define G7_ROT_DG1(v)        v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, (v))

static inline minifloat256 g7_clear_neg0(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

static inline float64 g7_pack_bf16_pairs(float64 d) {
    const bfloat128 b = convert_float128_to_bfloat128((float128){d, d}, SW_RHNE);
    return *((const float64*)&b);
}

#define G7_EXP2_DEG4(t, out) do {                                                               \
    const float64 _tt = (t);                                                                     \
    const int64 _nn = v_convert_f32_to_i32_b(_tt, SW_RHNE);                                      \
    const float64 _ff = _tt - v_convert_i32_to_f32_b(_nn, 0);                                    \
    const float64 _pp = (((0.0096181291f * _ff + 0.0555041087f) * _ff + 0.2402265070f) * _ff + 0.6931471806f) * _ff + 1.0f; \
    const int64 _bb = (_nn + 127) << 23;                                                         \
    (out) = _pp * (*((const float64*)&_bb));                                                     \
} while (0)

#define G7_SIGMOID2(z0, z1, o0, o1) do {                                                        \
    const float64 _z0 = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                           \
    const float64 _z1 = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                           \
    const float64 _t0 = _z0 * (-1.4426950408889634f) + 127.0f;                                   \
    const float64 _t1 = _z1 * (-1.4426950408889634f) + 127.0f;                                   \
    const int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE);                                      \
    const int64 _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE);                                      \
    const float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, 0);                                    \
    const float64 _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0);                                    \
    const float64 _p0 = ((0.0555041087f * _f0 + 0.2402265070f) * _f0 + 0.6931471806f) * _f0 + 1.0f; \
    const float64 _p1 = ((0.0555041087f * _f1 + 0.2402265070f) * _f1 + 0.6931471806f) * _f1 + 1.0f; \
    const int64 _b0 = _n0 << 23, _b1 = _n1 << 23;                                                \
    const float64 _d0 = 1.0f + _p0 * (*((const float64*)&_b0));                                  \
    const float64 _d1 = 1.0f + _p1 * (*((const float64*)&_b1));                                  \
    float64 _e0 = as_float64((int64)0x7ef311c3 - as_int64(_d0));                                 \
    float64 _e1 = as_float64((int64)0x7ef311c3 - as_int64(_d1));                                 \
    _e0 = _e0 * (2.0f - _d0 * _e0); _e1 = _e1 * (2.0f - _d1 * _e1);                              \
    _e0 = _e0 * (2.0f - _d0 * _e0); _e1 = _e1 * (2.0f - _d1 * _e1);                              \
    (o0) = _e0; (o1) = _e1;                                                                      \
} while (0)

#define G7_ROW_SUM1(V, C4, C2, C1) do {                                                         \
    float64 _s = 0.0f;                                                                           \
    (V) += v_f32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _s);              \
    (V) += v_f32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _s);              \
    (V) += v_f32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, _s);                                 \
    _s = v_f32_shuffle_b((V), (C4), 0, _s); (V) += _s;                                           \
    _s = v_f32_shuffle_b((V), (C2), 0, _s); (V) += _s;                                           \
    _s = v_f32_shuffle_b((V), (C1), 0, _s); (V) += _s;                                           \
} while (0)

#define G7_RSQRT(V, O) do {                                                                     \
    const float64 _v = (V);                                                                      \
    float64 _e = as_float64((int64)0x5f375a86 - (as_int64(_v) >> 1));                            \
    const float64 _h = _v * 0.5f;                                                                \
    _e = _e * (1.5f - _h * (_e * _e));                                                           \
    (O) = _e * (1.5f - _h * (_e * _e));                                                          \
} while (0)

void main(tensor qkvz, tensor ab, tensor conv_state_in, tensor conv_state_out,
          tensor conv_w, tensor neg_exp_A, tensor dt_bias,
          tensor rec_state_in, tensor rec_state_out, tensor norm_w,
          tensor x_s, tensor w_s_int, tensor gated_bf16, tensor gated_f8,
          tensor slot_ids,
          float eps, int T_slot_in, int flags, float inv_out_s, int gdn_layer_i, int B_lanes) {
    (void)conv_state_out;
    (void)rec_state_out;
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int T           = T_slot_in;
    const int apply_scale = flags & 1;
    const int emit_f8     = (inv_out_s > 0.0f) ? 1 : 0;
    const int gi_conv_off = gdn_layer_i * 3;
    const int gi_rec_off  = gdn_layer_i << 5;

    const float q_scale = 0.08838834764831845f;
    const float inv_d   = 1.0f / 128.0f;

    const uint64 lid    = read_lane_id_4b_b();
    const int64  lane16 = ((int64)lid) & 15;
    const uint64 l8     = lid & 7u;
    const uint64 c4_u   = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u   = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u   = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 shf_c4 = *((const uchar256*)&c4_u);
    const uchar256 shf_c2 = *((const uchar256*)&c2_u);
    const uchar256 shf_c1 = *((const uchar256*)&c1_u);

    const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
    const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
    const int64 pick_hi    = (int64)((lid >> 2) & 1u);

    const float64_pair_t nw_eo = dm_deinterleave_f32_128(
        v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, norm_w),
        v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, norm_w), shuf_eo, pick_hi);

    const float64 neg_a    = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, neg_exp_A);
    const float64 dt_b     = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, dt_bias);
    const float64 zero64   = 0.0f;
    const float128 zero128 = {0.0f, 0.0f};

    #pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int hk      = item / B_lanes;
        const int bi      = item - hk * B_lanes;
        const int hv0     = hk << 1;
        const int hv1     = hv0 | 1;
        const int rec_z0  = gi_rec_off + hv0;
        const int rec_z1  = gi_rec_off + hv1;
        const int row_off = bi * T;
        const int sid     = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, slot_ids));

        // 1. Compute (g_exp, beta) for hv0 and hv1 across t = 0..T-1
        float64 g0_v = 1.0f, b0_v = 0.0f;
        float64 g1_v = 1.0f, b1_v = 0.0f;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < T; ++t) {
            const float64 ab_lin = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){0, row_off + t, 0, 0, 0}, ab), SW_LINEAR).v1;
            const float64 b_v = v_f32_mov_dual_group_all_b(ab_lin, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, ab_lin);
            const float64 x_sp = ab_lin + dt_b;
            const float64 ax = v_f32_min_b(v_f32_abs_b(x_sp), 87.0f);
            const float64 bc = v_f32_min_b(v_f32_max_b(b_v, -87.0f), 87.0f);
            float64 u_sp, e_b;
            G7_EXP2_DEG4(ax * (-1.4426950408889634f), u_sp);
            G7_EXP2_DEG4(bc * (-1.4426950408889634f), e_b);
            const float64 d0 = 2.0f + u_sp, d1 = 1.0f + e_b;
            float64 r0 = as_float64((int64)0x7ef311c3 - as_int64(d0));
            float64 r1 = as_float64((int64)0x7ef311c3 - as_int64(d1));
            r0 = r0 * (2.0f - d0 * r0); r1 = r1 * (2.0f - d1 * r1);
            r0 = r0 * (2.0f - d0 * r0); r1 = r1 * (2.0f - d1 * r1);
            const float64 tt = u_sp * r0;
            const float64 t2 = tt * tt;
            const float64 ln1u = (2.0f * tt) * (1.0f + t2 * (0.33333334f + t2 * (0.20000000f + t2 * 0.14285715f)));
            const float64 sp = v_f32_max_b(x_sp, 0.0f) + ln1u;
            const float64 g_c = v_f32_max_b(neg_a * sp, -87.0f);
            float64 g_exp;
            G7_EXP2_DEG4(g_c * 1.4426950408889634f, g_exp);

            float64 ge_f = (hv0 & 8) ? v_f32_mov_group_b(g_exp, DM_ALL_MASK, DM_SWAP_GRP, g_exp) : g_exp;
            float64 r1_f = (hv0 & 8) ? v_f32_mov_group_b(r1,    DM_ALL_MASK, DM_SWAP_GRP, r1)    : r1;
            if (hv0 & 16) {
                ge_f = v_f32_mov_dual_group_all_b(ge_f, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, ge_f);
                r1_f = v_f32_mov_dual_group_all_b(r1_f, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, r1_f);
            } else {
                ge_f = v_f32_mov_dual_group_all_b(ge_f, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, ge_f);
                r1_f = v_f32_mov_dual_group_all_b(r1_f, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, r1_f);
            }
            const uchar256 sh_h0 = (uchar256)(0x80 | (hv0 & 7));
            const uchar256 sh_h1 = (uchar256)(0x80 | (hv1 & 7));
            g0_v = v_f32_sel_eq_i32_b(lane16, t, v_f32_shuffle_b(ge_f, sh_h0, 0, ge_f), g0_v);
            b0_v = v_f32_sel_eq_i32_b(lane16, t, v_f32_shuffle_b(r1_f, sh_h0, 0, r1_f), b0_v);
            g1_v = v_f32_sel_eq_i32_b(lane16, t, v_f32_shuffle_b(ge_f, sh_h1, 0, ge_f), g1_v);
            b1_v = v_f32_sel_eq_i32_b(lane16, t, v_f32_shuffle_b(r1_f, sh_h1, 0, r1_f), b1_v);
        }

        // 2. Conv1d + SiLU + L2-Norm for Q (qk=0) and K (qk=1) of hk
        #pragma clang loop unroll(disable)
        for (int qk = 0; qk < 2; ++qk) {
            const int ch = ((qk << 4) + hk) << 7;
            const int dst_base = qk << 4;
            const float sc = (qk == 0) ? q_scale : 1.0f;
            const float64 ws_ev = apply_scale ? v_f32_ld_tnsr_b((int5){ch,      0, 0, 0, 0}, w_s_int) : (float64)1.0f;
            const float64 ws_od = apply_scale ? v_f32_ld_tnsr_b((int5){ch + 64, 0, 0, 0, 0}, w_s_int) : (float64)1.0f;
            const float128 w0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){ch, 0, 0, 0, 0}, conv_w), SW_LINEAR);
            const float128 w1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){ch, 1, 0, 0, 0}, conv_w), SW_LINEAR);
            const float128 w2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){ch, 2, 0, 0, 0}, conv_w), SW_LINEAR);
            const float128 w3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){ch, 3, 0, 0, 0}, conv_w), SW_LINEAR);
            float128 c0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + 0, sid, 0, 0}, conv_state_in), SW_LINEAR);
            float128 c1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + 1, sid, 0, 0}, conv_state_in), SW_LINEAR);
            float128 c2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + 2, sid, 0, 0}, conv_state_in), SW_LINEAR);

            #pragma clang loop unroll(disable)
            for (int t = 0; t < T; ++t) {
                const int rt = row_off + t;
                bfloat128 x0_bf = v_bf16_ld_tnsr_b((int5){ch, rt, 0, 0, 0}, qkvz);
                if (apply_scale) {
                    const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, rt, 0, 0, 0}, x_s), 0);
                    const float64_pair_t p = v_convert_bf16_to_f32_all_b(x0_bf);
                    x0_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){(p.v1 * ws_ev) * xs, (p.v2 * ws_od) * xs});
                }
                const float128 x0 = convert_bfloat128_to_float128(x0_bf, SW_LINEAR);
                const float64 s_lo = v_f32_mac_b(x0.v1, w3.v1, v_f32_mac_b(c2.v1, w2.v1, v_f32_mac_b(c1.v1, w1.v1, c0.v1 * w0.v1)));
                const float64 s_hi = v_f32_mac_b(x0.v2, w3.v2, v_f32_mac_b(c2.v2, w2.v2, v_f32_mac_b(c1.v2, w1.v2, c0.v2 * w0.v2)));
                float64 sig_lo, sig_hi;
                G7_SIGMOID2(s_lo, s_hi, sig_lo, sig_hi);
                const float64 y_lo = s_lo * sig_lo, y_hi = s_hi * sig_hi;
                float64 ss = y_lo * y_lo + y_hi * y_hi;
                G7_ROW_SUM1(ss, shf_c4, shf_c2, shf_c1);
                float64 e;
                G7_RSQRT(ss + 1.0e-6f, e);
                e = e * sc;
                g7_QK[dst_base + 2 * t + 0] = y_lo * e;
                g7_QK[dst_base + 2 * t + 1] = y_hi * e;
                c0 = c1; c1 = c2; c2 = x0;
            }
        }

        // Exact non-FMA q[t] . k[t] matching v2_gdn_conv_scan_bf16 / v3_gdn_batch_bf16 BIT-FOR-BIT!
        float64 qk_v = 0.0f;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < T; ++t) {
            float64 d = g7_QK[2 * t + 0] * g7_QK[16 + 2 * t + 0] + g7_QK[2 * t + 1] * g7_QK[16 + 2 * t + 1];
            G7_ROW_SUM1(d, shf_c4, shf_c2, shf_c1);
            qk_v = v_f32_sel_eq_i32_b(lane16, t, d, qk_v);
        }

        // 3. Pass 0: 4-Row Dual-Head HBM-Pipelined SW_L0CS Load -> g7_S0[128], g7_S1[128] + (kS0, qS0, kS1, qS1)!
        float128 ks0 = {0.0f, 0.0f}, qs0 = {0.0f, 0.0f};
        float128 ks1 = {0.0f, 0.0f}, qs1 = {0.0f, 0.0f};
        const int save_vlm = (T > 1) ? 1 : 0;
        #pragma clang loop unroll(disable)
        for (int seg = 0; seg < 2; ++seg) {
            float64 vk = g7_QK[16 + seg];
            float64 vq = g7_QK[seg];
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 4; ++d) {
                float64 dk = g7_pack_bf16_pairs(G7_BCAST_DG0(vk));
                float64 dq = g7_pack_bf16_pairs(G7_BCAST_DG0(vq));
                vk = G7_ROT_DG1(vk); vq = G7_ROT_DG1(vq);
                const int rbase = (seg << 6) + (d << 4);
                #pragma clang loop unroll(disable)
                for (int blk = 0; blk < 2; ++blk) {
                    const int rb = rbase + (blk << 3);
                    #pragma clang loop unroll(disable)
                    for (int hp = 0; hp < 4; ++hp) {
                        const int h2 = hp << 1;
                        const int r0 = rb + h2;
                        const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0, r0 + 0, rec_z0, sid, 0}, rec_state_in, SW_L0CS);
                        const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0, r0 + 0, rec_z1, sid, 0}, rec_state_in, SW_L0CS);
                        const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){0, r0 + 1, rec_z0, sid, 0}, rec_state_in, SW_L0CS);
                        const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){0, r0 + 1, rec_z1, sid, 0}, rec_state_in, SW_L0CS);
                        if (save_vlm) {
                            g7_S0[r0 + 0] = a0; g7_S1[r0 + 0] = b0;
                            g7_S0[r0 + 1] = a1; g7_S1[r0 + 1] = b1;
                        }
                        const uchar256 s0 = (uchar256)(0x80 | h2), s1 = (uchar256)(0x80 | (h2 | 1));
                        const float64 ck0 = v_f32_shuffle_b(dk, s0, 0, zero64), cq0 = v_f32_shuffle_b(dq, s0, 0, zero64);
                        const float64 ck1 = v_f32_shuffle_b(dk, s1, 0, zero64), cq1 = v_f32_shuffle_b(dq, s1, 0, zero64);
                        ks0 = v_bf16_mac_acc32_b(a0, as_bfloat128(ck0), ks0);
                        ks1 = v_bf16_mac_acc32_b(b0, as_bfloat128(ck0), ks1);
                        qs0 = v_bf16_mac_acc32_b(a0, as_bfloat128(cq0), qs0);
                        qs1 = v_bf16_mac_acc32_b(b0, as_bfloat128(cq0), qs1);
                        ks0 = v_bf16_mac_acc32_b(a1, as_bfloat128(ck1), ks0);
                        ks1 = v_bf16_mac_acc32_b(b1, as_bfloat128(ck1), ks1);
                        qs0 = v_bf16_mac_acc32_b(a1, as_bfloat128(cq1), qs0);
                        qs1 = v_bf16_mac_acc32_b(b1, as_bfloat128(cq1), qs1);
                    }
                    dk = v_f32_mov_group_b(dk, DM_ALL_MASK, DM_SWAP_GRP, dk);
                    dq = v_f32_mov_group_b(dq, DM_ALL_MASK, DM_SWAP_GRP, dq);
                }
            }
        }

        // Load initial V conv_state for hv0 & hv1 into 1.5 KiB VLM (zero HBM reads inside t-loop!)
        const int ch_v0 = (32 + hv0) << 7;
        const int ch_v1 = (32 + hv1) << 7;
        g7_vc[0] = v_bf16_ld_tnsr_b((int5){ch_v0, gi_conv_off + 0, sid, 0, 0}, conv_state_in);
        g7_vc[1] = v_bf16_ld_tnsr_b((int5){ch_v0, gi_conv_off + 1, sid, 0, 0}, conv_state_in);
        g7_vc[2] = v_bf16_ld_tnsr_b((int5){ch_v0, gi_conv_off + 2, sid, 0, 0}, conv_state_in);
        g7_vc[3] = v_bf16_ld_tnsr_b((int5){ch_v1, gi_conv_off + 0, sid, 0, 0}, conv_state_in);
        g7_vc[4] = v_bf16_ld_tnsr_b((int5){ch_v1, gi_conv_off + 1, sid, 0, 0}, conv_state_in);
        g7_vc[5] = v_bf16_ld_tnsr_b((int5){ch_v1, gi_conv_off + 2, sid, 0, 0}, conv_state_in);

        // 4. Exact Per-Token BF16-Rounded Dual-Head Scan for t = 0..T-1 (ZERO HBM writes!)
        #pragma clang loop unroll(disable)
        for (int t = 0; t < T; ++t) {
            const int rt = row_off + t;
            const float64 xs  = apply_scale ? v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, rt, 0, 0, 0}, x_s), 0) : (float64)1.0f;
            const float64 qkt = G7_BCAST_LANE(qk_v, t);
            const float64 gt0 = G7_BCAST_LANE(g0_v, t), bt0 = G7_BCAST_LANE(b0_v, t);
            const float64 gt1 = G7_BCAST_LANE(g1_v, t), bt1 = G7_BCAST_LANE(b1_v, t);

            bfloat128 gbf0 = (bfloat128)0, gbf1 = (bfloat128)0;
            bfloat128 u0_bf = (bfloat128)0, u1_bf = (bfloat128)0;

            #pragma clang loop unroll(disable)
            for (int sub = 0; sub < 2; ++sub) {
                const int hv    = hv0 | sub;
                const int ch_v  = (32 + hv) << 7;
                const int z_col = 8192 + (hv << 7);
                const int vcb   = sub * 3;
                const float64 gt = (sub == 0) ? gt0 : gt1;
                const float64 bt = (sub == 0) ? bt0 : bt1;
                const float128 ks_cur = (sub == 0) ? ks0 : ks1;
                const float128 qs_cur = (sub == 0) ? qs0 : qs1;

                bfloat128 vx_bf = v_bf16_ld_tnsr_b((int5){ch_v, rt, 0, 0, 0}, qkvz);
                if (apply_scale) {
                    const float64 vws_ev = v_f32_ld_tnsr_b((int5){ch_v,      0, 0, 0, 0}, w_s_int);
                    const float64 vws_od = v_f32_ld_tnsr_b((int5){ch_v + 64, 0, 0, 0, 0}, w_s_int);
                    const float64_pair_t vp = v_convert_bf16_to_f32_all_b(vx_bf);
                    vx_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){(vp.v1 * vws_ev) * xs, (vp.v2 * vws_od) * xs});
                }
                const float64_pair_t vw0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_v, 0, 0, 0, 0}, conv_w));
                const float64_pair_t vw1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_v, 1, 0, 0, 0}, conv_w));
                const float64_pair_t vw2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_v, 2, 0, 0, 0}, conv_w));
                const float64_pair_t vw3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_v, 3, 0, 0, 0}, conv_w));
                const float64_pair_t vc0 = v_convert_bf16_to_f32_all_b(g7_vc[vcb + 0]);
                const float64_pair_t vc1 = v_convert_bf16_to_f32_all_b(g7_vc[vcb + 1]);
                const float64_pair_t vc2 = v_convert_bf16_to_f32_all_b(g7_vc[vcb + 2]);
                const float64_pair_t vx0 = v_convert_bf16_to_f32_all_b(vx_bf);
                g7_vc[vcb + 0] = g7_vc[vcb + 1];
                g7_vc[vcb + 1] = g7_vc[vcb + 2];
                g7_vc[vcb + 2] = vx_bf;

                const float64 sv_ev = v_f32_mac_b(vx0.v1, vw3.v1, v_f32_mac_b(vc2.v1, vw2.v1, v_f32_mac_b(vc1.v1, vw1.v1, vc0.v1 * vw0.v1)));
                const float64 sv_od = v_f32_mac_b(vx0.v2, vw3.v2, v_f32_mac_b(vc2.v2, vw2.v2, v_f32_mac_b(vc1.v2, vw1.v2, vc0.v2 * vw0.v2)));
                float64 vsig_ev, vsig_od;
                G7_SIGMOID2(sv_ev, sv_od, vsig_ev, vsig_od);
                const float64 vt_ev = sv_ev * vsig_ev;
                const float64 vt_od = sv_od * vsig_od;

                const float64 u_ev = bt * (vt_ev - gt * ks_cur.v1);
                const float64 u_od = bt * (vt_od - gt * ks_cur.v2);
                const float64 o_ev = v_f32_mac_b(qkt, u_ev, gt * qs_cur.v1);
                const float64 o_od = v_f32_mac_b(qkt, u_od, gt * qs_cur.v2);

                const bfloat128 ubf = convert_float128_to_bfloat128((float128){u_ev, u_od}, SW_RHNE);
                if (sub == 0) u0_bf = ubf; else u1_bf = ubf;

                float64 sq = o_ev * o_ev + o_od * o_od;
                G7_ROW_SUM1(sq, shf_c4, shf_c2, shf_c1);
                float64 rstd;
                G7_RSQRT(sq * inv_d + eps, rstd);

                float64_pair_t zp = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){z_col, rt, 0, 0, 0}, qkvz));
                if (apply_scale) {
                    const float64 zws_ev = v_f32_ld_tnsr_b((int5){z_col,      0, 0, 0, 0}, w_s_int);
                    const float64 zws_od = v_f32_ld_tnsr_b((int5){z_col + 64, 0, 0, 0, 0}, w_s_int);
                    zp.v1 = (zp.v1 * zws_ev) * xs;
                    zp.v2 = (zp.v2 * zws_od) * xs;
                }
                float64 sig_ev, sig_od;
                G7_SIGMOID2(zp.v1, zp.v2, sig_ev, sig_od);
                const bfloat128 gbf = v_convert_f32_to_bf16_all_b((float64_pair_t){
                    ((o_ev * rstd) * nw_eo.v1) * sig_ev,
                    ((o_od * rstd) * nw_eo.v2) * sig_od
                });
                if (sub == 0) gbf0 = gbf; else gbf1 = gbf;
            }

            if (emit_f8) {
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(gbf0);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(gbf1);
                const minifloat256 q = g7_clear_neg0(dm_f32_interleaved_to_f8_256(
                    v_f32_min_b(v_f32_max_b(f0.v1 * inv_out_s, -240.0f), 240.0f),
                    v_f32_min_b(v_f32_max_b(f0.v2 * inv_out_s, -240.0f), 240.0f),
                    v_f32_min_b(v_f32_max_b(f1.v1 * inv_out_s, -240.0f), 240.0f),
                    v_f32_min_b(v_f32_max_b(f1.v2 * inv_out_s, -240.0f), 240.0f)));
                v_f8_st_tnsr((int5){hk << 8, rt, 0, 0, 0}, gated_f8, q);
            } else {
                v_bf16_st_tnsr((int5){hv0 << 7, rt, 0, 0, 0}, gated_bf16, gbf0);
                v_bf16_st_tnsr((int5){hv1 << 7, rt, 0, 0, 0}, gated_bf16, gbf1);
            }

            // Fused 0-Stall Dual-Head VLM State Update (exact BF16 rounding!) + Next-Token Projection
            if (t + 1 < T) {
                const bfloat128 g0_bf = convert_float128_to_bfloat128((float128){gt0, gt0}, SW_RHNE);
                const bfloat128 g1_bf = convert_float128_to_bfloat128((float128){gt1, gt1}, SW_RHNE);
                const int tn = t + 1;
                ks0 = zero128; qs0 = zero128;
                ks1 = zero128; qs1 = zero128;

                #pragma clang loop unroll(disable)
                for (int seg = 0; seg < 2; ++seg) {
                    float64 vkt = g7_QK[16 + 2 * t  + seg];
                    float64 vkn = g7_QK[16 + 2 * tn + seg];
                    float64 vqn = g7_QK[2 * tn      + seg];
                    #pragma clang loop unroll(disable)
                    for (int d = 0; d < 4; ++d) {
                        float64 dkt = g7_pack_bf16_pairs(G7_BCAST_DG0(vkt));
                        float64 dkn = g7_pack_bf16_pairs(G7_BCAST_DG0(vkn));
                        float64 dqn = g7_pack_bf16_pairs(G7_BCAST_DG0(vqn));
                        vkt = G7_ROT_DG1(vkt); vkn = G7_ROT_DG1(vkn); vqn = G7_ROT_DG1(vqn);
                        const int rbase = (seg << 6) + (d << 4);
                        #pragma clang loop unroll(disable)
                        for (int blk = 0; blk < 2; ++blk) {
                            const int rb = rbase + (blk << 3);
                            #pragma clang loop unroll(disable)
                            for (int hp = 0; hp < 4; ++hp) {
                                const int r0 = rb + (hp << 1);
                                const uchar256 s0 = (uchar256)(0x80 | (hp << 1));
                                const uchar256 s1 = (uchar256)(0x80 | ((hp << 1) | 1));

                                // Interleaved 2-row dual-head updates (4 independent accumulators -> 0 stalls, compact L1I!)
                                float128 p0 = v_bf16_mac_acc32_b(g7_S0[r0 + 0], g0_bf, zero128);
                                float128 q0 = v_bf16_mac_acc32_b(g7_S1[r0 + 0], g1_bf, zero128);
                                float128 p1 = v_bf16_mac_acc32_b(g7_S0[r0 + 1], g0_bf, zero128);
                                float128 q1 = v_bf16_mac_acc32_b(g7_S1[r0 + 1], g1_bf, zero128);
                                const float64 ct0 = v_f32_shuffle_b(dkt, s0, 0, zero64);
                                const float64 ct1 = v_f32_shuffle_b(dkt, s1, 0, zero64);
                                p0 = v_bf16_mac_acc32_b(u0_bf, as_bfloat128(ct0), p0);
                                q0 = v_bf16_mac_acc32_b(u1_bf, as_bfloat128(ct0), q0);
                                p1 = v_bf16_mac_acc32_b(u0_bf, as_bfloat128(ct1), p1);
                                q1 = v_bf16_mac_acc32_b(u1_bf, as_bfloat128(ct1), q1);
                                const bfloat128 n0 = convert_float128_to_bfloat128(p0, SW_RHNE);
                                const bfloat128 m0 = convert_float128_to_bfloat128(q0, SW_RHNE);
                                const bfloat128 n1 = convert_float128_to_bfloat128(p1, SW_RHNE);
                                const bfloat128 m1 = convert_float128_to_bfloat128(q1, SW_RHNE);
                                g7_S0[r0 + 0] = n0; g7_S1[r0 + 0] = m0;
                                g7_S0[r0 + 1] = n1; g7_S1[r0 + 1] = m1;

                                const float64 ck0 = v_f32_shuffle_b(dkn, s0, 0, zero64), cq0 = v_f32_shuffle_b(dqn, s0, 0, zero64);
                                const float64 ck1 = v_f32_shuffle_b(dkn, s1, 0, zero64), cq1 = v_f32_shuffle_b(dqn, s1, 0, zero64);
                                ks0 = v_bf16_mac_acc32_b(n0, as_bfloat128(ck0), ks0);
                                ks1 = v_bf16_mac_acc32_b(m0, as_bfloat128(ck0), ks1);
                                qs0 = v_bf16_mac_acc32_b(n0, as_bfloat128(cq0), qs0);
                                qs1 = v_bf16_mac_acc32_b(m0, as_bfloat128(cq0), qs1);
                                ks0 = v_bf16_mac_acc32_b(n1, as_bfloat128(ck1), ks0);
                                ks1 = v_bf16_mac_acc32_b(m1, as_bfloat128(ck1), ks1);
                                qs0 = v_bf16_mac_acc32_b(n1, as_bfloat128(cq1), qs0);
                                qs1 = v_bf16_mac_acc32_b(m1, as_bfloat128(cq1), qs1);
                            }
                            dkt = v_f32_mov_group_b(dkt, DM_ALL_MASK, DM_SWAP_GRP, dkt);
                            dkn = v_f32_mov_group_b(dkn, DM_ALL_MASK, DM_SWAP_GRP, dkn);
                            dqn = v_f32_mov_group_b(dqn, DM_ALL_MASK, DM_SWAP_GRP, dqn);
                        }
                    }
                }
            }
        }
    }
}
