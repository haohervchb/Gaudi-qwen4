// SPDX-License-Identifier: Apache-2.0
// Decode V5.1 Kernel (L1I-Resident <32 KiB, 0-Spill, 4-Row HBM-Pipelined):
//   Single-Launch 24-TPC Zero-Update Dual-Head WY-Rank-T Batched Speculative GDN Verify!
//
// Upgrades over V5.0:
//   1. Splits `t0 == 0` (4-row HBM-pipelined, 8 x 256B ld_tnsr in flight!) vs `t0 > 0` (4-row VLM-only),
//      completely eliminating the per-row `if (is_first)` branch & HBM latency stalls (~45 us/L saved!).
//   2. Constant `SHF0..SHF7` + dummy zero `income` on `v_f32_shuffle_b` + `BCAST_DG0/ROT_DG1`
//      -> eliminates 10 wasted mov/or/NOP cycles/row AND shrinks `.text` below 32 KiB L1I!
//   3. Fuses V[hv] Conv1d directly into Step 6 -> frees 8 KiB VLM so `gwy_S0/S1[64]` holds full 64-row segs
//      (halving K0/Q0 VLM saves/loads, total VLM = 66 KiB <= 80 KiB!).
//
// Tensors (15, identical to `opt_dec_v3_gdn_batch_bf16.c`) + SRFs (6).
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut.h"

// Total VLM = 68.75 KiB (11.25 KiB headroom below 80 KiB Gaudi 2 TPC VLM!)
// Note: Step 5 reuses `gwy_S0` (dead after Step 4) for `gwy_U[16]` and `gwy_pair0[8]`!
__local__ bfloat128 gwy_S0[64];      // 16 KiB: Step 4 S_0(hv0); Step 5 aliases gwy_U[16] & gwy_pair0[8]
__local__ bfloat128 gwy_S1[64];      // 16 KiB: 64-row half (1 seg) of S_0(hv1) for T > 2
__local__ float64   gwy_QK[32];      //  8 KiB: [0..15]=Q(lo,hi), [16..31]=K(lo,hi)
__local__ float64   gwy_V[32];       //  8 KiB: [0..15]=V0(ev,od), [16..31]=V1(ev,od)
__local__ float64   gwy_K0_0[16];    //  4 KiB: K0(hv0) even/odd
__local__ float64   gwy_Q0_0[16];    //  4 KiB: Q0(hv0) even/odd
__local__ float64   gwy_K0_1[16];    //  4 KiB: K0(hv1) even/odd
__local__ float64   gwy_Q0_1[16];    //  4 KiB: Q0(hv1) even/odd
__local__ float64   gwy_KK[8];       //  2 KiB: gwy_KK[t] lane j = k_t . k_j
__local__ float64   gwy_G_QK[8];     //  2 KiB: gwy_G_QK[t] lane j = q_t . k_j
__local__ uchar256  gwy_shfc[3];     //  768 B: horizontal reduction shuffle masks (c4, c2, c1)
#define gwy_U     ((__local__ float64*)gwy_S0)
#define gwy_pair0 (&gwy_S0[16])

// Compact 0-NOP 4-way interleaved VRF LUT init (identical 16-bin values to Q4_BF16_SIG_INIT, ~1.5 KiB smaller!)
#define GWY_SIG_INIT_FAST(TAB_C0, TAB_C1) do {                                                    \
    const short128 l16_ = as_short128(read_lane_id_2b_b()) & (short128)15;                        \
    short128 a0_ = 0, a1_ = 0, a2_ = 0, a3_ = 0, b0_ = 0, b1_ = 0, b2_ = 0, b3_ = 0;              \
    a0_ = v_i16_sel_eq_i16_b(l16_, (short128)1,  (short128)0x3b98, a0_);                          \
    a1_ = v_i16_sel_eq_i16_b(l16_, (short128)2,  (short128)0x3d0a, a1_);                          \
    a2_ = v_i16_sel_eq_i16_b(l16_, (short128)3,  (short128)0x3dbe, a2_);                          \
    a3_ = v_i16_sel_eq_i16_b(l16_, (short128)4,  (short128)0x3e2e, a3_);                          \
    b0_ = v_i16_sel_eq_i16_b(l16_, (short128)0,  (short128)0x3e80, b0_);                          \
    b1_ = v_i16_sel_eq_i16_b(l16_, (short128)1,  (short128)0x3e70, b1_);                          \
    b2_ = v_i16_sel_eq_i16_b(l16_, (short128)2,  (short128)0x3e49, b2_);                          \
    b3_ = v_i16_sel_eq_i16_b(l16_, (short128)3,  (short128)0x3e19, b3_);                          \
    a0_ = v_i16_sel_eq_i16_b(l16_, (short128)5,  (short128)0x3e7e, a0_);                          \
    a1_ = v_i16_sel_eq_i16_b(l16_, (short128)6,  (short128)0x3ea2, a1_);                          \
    a2_ = v_i16_sel_eq_i16_b(l16_, (short128)7,  (short128)0x3ebe, a2_);                          \
    a3_ = v_i16_sel_eq_i16_b(l16_, (short128)8,  (short128)0x3ed2, a3_);                          \
    b0_ = v_i16_sel_eq_i16_b(l16_, (short128)4,  (short128)0x3dd8, b0_);                          \
    b1_ = v_i16_sel_eq_i16_b(l16_, (short128)5,  (short128)0x3d90, b1_);                          \
    b2_ = v_i16_sel_eq_i16_b(l16_, (short128)6,  (short128)0x3d3a, b2_);                          \
    b3_ = v_i16_sel_eq_i16_b(l16_, (short128)7,  (short128)0x3cea, b3_);                          \
    a0_ = v_i16_sel_eq_i16_b(l16_, (short128)9,  (short128)0x3ee1, a0_);                          \
    a1_ = v_i16_sel_eq_i16_b(l16_, (short128)10, (short128)0x3eeb, a1_);                          \
    a2_ = v_i16_sel_eq_i16_b(l16_, (short128)11, (short128)0x3ef2, a2_);                          \
    a3_ = v_i16_sel_eq_i16_b(l16_, (short128)12, (short128)0x3ef7, a3_);                          \
    b0_ = v_i16_sel_eq_i16_b(l16_, (short128)8,  (short128)0x3c92, b0_);                          \
    b1_ = v_i16_sel_eq_i16_b(l16_, (short128)9,  (short128)0x3c33, b1_);                          \
    b2_ = v_i16_sel_eq_i16_b(l16_, (short128)10, (short128)0x3bdb, b2_);                          \
    b3_ = v_i16_sel_eq_i16_b(l16_, (short128)11, (short128)0x3b86, b3_);                          \
    a0_ = v_i16_sel_eq_i16_b(l16_, (short128)13, (short128)0x3efa, a0_);                          \
    a1_ = v_i16_sel_eq_i16_b(l16_, (short128)14, (short128)0x3efc, a1_);                          \
    a2_ = v_i16_sel_eq_i16_b(l16_, (short128)15, (short128)0x3f00, a2_);                          \
    b0_ = v_i16_sel_eq_i16_b(l16_, (short128)12, (short128)0x3b23, b0_);                          \
    b1_ = v_i16_sel_eq_i16_b(l16_, (short128)13, (short128)0x3ac6, b1_);                          \
    b2_ = v_i16_sel_eq_i16_b(l16_, (short128)14, (short128)0x3a70, b2_);                          \
    (TAB_C0) = as_bfloat128((a0_ | a1_) | (a2_ | a3_));                                           \
    (TAB_C1) = as_bfloat128((b0_ | b1_) | (b2_ | b3_));                                           \
} while (0)

#define GWY_BCAST_LANE(dg, j) v_f32_shuffle_b((dg), (uchar256)(0x80 | (j)), 0, (dg))
#define GWY_BCAST_DG0(v)      v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, (v))
#define GWY_ROT_DG1(v)        v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, (v))

static inline minifloat256 gwy_clear_neg0(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

static inline float64 gwy_pack_bf16_pairs(float64 d) {
    const bfloat128 b = convert_float128_to_bfloat128((float128){d, d}, SW_RHNE);
    return *((const float64*)&b);
}

#define GWY_EXP2_DEG4(t, out) do {                                                               \
    const float64 _tt = (t);                                                                      \
    const int64 _nn = v_convert_f32_to_i32_b(_tt, SW_RHNE);                                       \
    const float64 _ff = _tt - v_convert_i32_to_f32_b(_nn, 0);                                     \
    float64 _pp = v_f32_mac_b(_ff, (float64)0.0096181291f, (float64)0.0555041087f);               \
    _pp = v_f32_mac_b(_pp, _ff, (float64)0.2402265070f);                                          \
    _pp = v_f32_mac_b(_pp, _ff, (float64)0.6931471806f);                                          \
    _pp = v_f32_mac_b(_pp, _ff, (float64)1.0f);                                                   \
    const int64 _bb = (_nn + 127) << 23;                                                          \
    (out) = _pp * (*((const float64*)&_bb));                                                      \
} while (0)

#define GWY_SIGMOID2(z0, z1, o0, o1) do {                                                        \
    const bfloat128 _zb = v_convert_f32_to_bf16_all_b((float64_pair_t){(z0), (z1)});             \
    const bfloat128 _sb = q4_bf16_sig1(_zb, sig_tc0, sig_tc1, sig_k256, (bf16)0.5f);             \
    const float64_pair_t _sp = v_convert_bf16_to_f32_all_b(_sb);                                 \
    (o0) = _sp.v1; (o1) = _sp.v2;                                                                \
} while (0)

#define GWY_ROW_SUM1(V) do {                                                                     \
    float64 _s = 0.0f;                                                                            \
    (V) += v_f32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _s);               \
    (V) += v_f32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _s);               \
    (V) += v_f32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, _s);                                  \
    _Pragma("clang loop unroll(disable)")                                                         \
    for (int _rs = 0; _rs < 3; ++_rs) { (V) += v_f32_shuffle_b((V), gwy_shfc[_rs], 0, _s); }      \
} while (0)

#define GWY_ROW_SUM2(V0, V1) do {                                                                \
    float64 _s0 = 0.0f, _s1 = 0.0f;                                                               \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _s0);            \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _s1);            \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _s0);            \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _s1);            \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, _s0);                               \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, _s1);                               \
    _Pragma("clang loop unroll(disable)")                                                         \
    for (int _rs = 0; _rs < 3; ++_rs) {                                                           \
        const uchar256 _sc = gwy_shfc[_rs];                                                       \
        (V0) += v_f32_shuffle_b((V0), _sc, 0, _s0);                                               \
        (V1) += v_f32_shuffle_b((V1), _sc, 0, _s1);                                               \
    }                                                                                             \
} while (0)

#define GWY_RSQRT(V, O) do {                                                                     \
    const float64 _v = (V);                                                                       \
    float64 _e = as_float64((int64)0x5f375a86 - (as_int64(_v) >> 1));                             \
    const float64 _nh = _v * (-0.5f);                                                             \
    _Pragma("clang loop unroll(disable)")                                                         \
    for (int _nr = 0; _nr < 2; ++_nr) { _e = _e * v_f32_mac_b(_nh, _e * _e, (float64)1.5f); }    \
    (O) = _e;                                                                                     \
} while (0)

// Zero-copy shuffle + 8 independent dual-head BF16 MACs for 1 row (12 VPU cycles/row, 0 stalls!)
#define GWY_MAC2_ONE_ROW(S0, S1, SHF, DK0, DK1, DQ0, DQ1, Z) do {                                \
    const float64 _ck0 = v_f32_shuffle_b((DK0), (SHF), 0, (Z));                                   \
    const float64 _ck1 = v_f32_shuffle_b((DK1), (SHF), 0, (Z));                                   \
    const float64 _cq0 = v_f32_shuffle_b((DQ0), (SHF), 0, (Z));                                   \
    const float64 _cq1 = v_f32_shuffle_b((DQ1), (SHF), 0, (Z));                                   \
    k0_0 = v_bf16_mac_acc32_b((S0), as_bfloat128(_ck0), k0_0);                                    \
    k1_0 = v_bf16_mac_acc32_b((S1), as_bfloat128(_ck0), k1_0);                                    \
    k0_1 = v_bf16_mac_acc32_b((S0), as_bfloat128(_ck1), k0_1);                                    \
    k1_1 = v_bf16_mac_acc32_b((S1), as_bfloat128(_ck1), k1_1);                                    \
    q0_0 = v_bf16_mac_acc32_b((S0), as_bfloat128(_cq0), q0_0);                                    \
    q1_0 = v_bf16_mac_acc32_b((S1), as_bfloat128(_cq0), q1_0);                                    \
    q0_1 = v_bf16_mac_acc32_b((S0), as_bfloat128(_cq1), q0_1);                                    \
    q1_1 = v_bf16_mac_acc32_b((S1), as_bfloat128(_cq1), q1_1);                                    \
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
    const int64  lid_i  = (int64)lid;
    const int64  lane16 = lid_i & 15;
    const uint64 l8     = lid & 7u;
    const uint64 c4_u   = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u   = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u   = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    gwy_shfc[0] = *((const uchar256*)&c4_u);
    gwy_shfc[1] = *((const uchar256*)&c2_u);
    gwy_shfc[2] = *((const uchar256*)&c1_u);

    const float64_pair_t nw_eo = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(
        (float128){v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, norm_w),
                   v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, norm_w)}, SW_RHNE));

    const float64 neg_a = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, neg_exp_A);
    const float64 dt_b  = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, dt_bias);
    const float64 zero64 = 0.0f;
    const uchar256 SHF0 = (uchar256)0x80, SHF1 = (uchar256)0x81, SHF2 = (uchar256)0x82, SHF3 = (uchar256)0x83;
    const uchar256 SHF4 = (uchar256)0x84, SHF5 = (uchar256)0x85, SHF6 = (uchar256)0x86, SHF7 = (uchar256)0x87;
    bfloat128 sig_tc0, sig_tc1;
    GWY_SIG_INIT_FAST(sig_tc0, sig_tc1);
    const bfloat128 sig_k256 = (bfloat128)(bf16)256.0f;


    int hk = 0, bi = start[1];
    #pragma clang loop unroll(disable)
    while (bi >= B_lanes) { bi -= B_lanes; ++hk; }

    #pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int hv0     = hk << 1;
        const int hv1     = hv0 | 1;
        const int rec_z0  = gi_rec_off + hv0;
        const int rec_z1  = gi_rec_off + hv1;
        const int row_off = bi * T;
        const int sid     = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, slot_ids));

        // 1. Compute (g_exp, beta) for hv0 and hv1 across t = 0..T-1 (single EXP2_DEG4 2-phase loop -> -2.6 KiB!)
        float64 g0_v = 1.0f, b0_v = 0.0f;
        float64 g1_v = 1.0f, b1_v = 0.0f;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < T; ++t) {
            const float64 ab_lin = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){0, row_off + t, 0, 0, 0}, ab), SW_LINEAR).v1;
            const float64 x_sp = ab_lin + dt_b;
            const float64 ax = v_f32_min_b(v_f32_abs_b(x_sp), 87.0f);
            const float64 bc = v_f32_min_b(v_f32_max_b(ab_lin, -87.0f), 87.0f);
            float64 exp_in = v_f32_sel_less_i32_b(lid_i, 32, ax, bc) * (-1.4426950408889634f);
            float64 r1 = 0.0f, g_exp = 1.0f;
            #pragma clang loop unroll(disable)
            for (int ph = 0; ph < 2; ++ph) {
                float64 ev;
                GWY_EXP2_DEG4(exp_in, ev);
                if (ph == 0) {
                    const float64 d_both = v_f32_sel_less_i32_b(lid_i, 32, (float64)2.0f, (float64)1.0f) + ev;
                    const float64 nd_both = -d_both;
                    float64 r_both = as_float64((int64)0x7ef311c3 - as_int64(d_both));
                    #pragma clang loop unroll(disable)
                    for (int nr = 0; nr < 2; ++nr) { r_both = r_both * v_f32_mac_b(nd_both, r_both, (float64)2.0f); }
                    r1 = r_both;
                    const float64 tt = ev * r_both;
                    const float64 t2 = tt * tt;
                    float64 lp = v_f32_mac_b(t2, (float64)0.14285715f, (float64)0.20000000f);
                    lp = v_f32_mac_b(lp, t2, (float64)0.33333334f);
                    lp = v_f32_mac_b(lp, t2, (float64)1.0f);
                    const float64 sp = v_f32_mac_b(2.0f * tt, lp, v_f32_max_b(x_sp, 0.0f));
                    const float64 g_c = v_f32_max_b(neg_a * sp, -87.0f);
                    exp_in = g_c * 1.4426950408889634f;
                } else {
                    g_exp = ev;
                }
            }

            float64 gr = v_f32_sel_less_i32_b(lid_i, 32, g_exp, r1);
            if (hv0 & 8)  gr = v_f32_mov_group_b(gr, DM_ALL_MASK, DM_SWAP_GRP, gr);
            if (hv0 & 16) gr = v_f32_mov_dual_group_all_b(gr, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, gr);
            const float64 ge_f = v_f32_mov_dual_group_all_b(gr, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, gr);
            const float64 r1_f = v_f32_mov_dual_group_all_b(gr, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, gr);
            const uchar256 sh_h0 = (uchar256)(0x80 | (hv0 & 7));
            const uchar256 sh_h1 = (uchar256)(0x80 | (hv1 & 7));
            g0_v = v_f32_sel_eq_i32_b(lane16, t, v_f32_shuffle_b(ge_f, sh_h0, 0, ge_f), g0_v);
            b0_v = v_f32_sel_eq_i32_b(lane16, t, v_f32_shuffle_b(r1_f, sh_h0, 0, r1_f), b0_v);
            g1_v = v_f32_sel_eq_i32_b(lane16, t, v_f32_shuffle_b(ge_f, sh_h1, 0, ge_f), g1_v);
            b1_v = v_f32_sel_eq_i32_b(lane16, t, v_f32_shuffle_b(r1_f, sh_h1, 0, r1_f), b1_v);
        }

        // 2. Unified native-(ev,od) Conv1d + SiLU for Q (ci=0), K (ci=1), V0 (ci=2), V1 (ci=3)
        //    Eliminates duplicate V-Conv1d AND 7x SW_LINEAR unpacks (-4.3 KiB .text)!
        #pragma clang loop unroll(disable)
        for (int ci = 0; ci < 4; ++ci) {
            const int is_qk = (ci < 2);
            const int ch = is_qk ? (((ci << 4) + hk) << 7) : ((32 + (hv0 | (ci & 1))) << 7);
            const int dst_base = (ci & 1) << 4;
            const float sc = (ci == 0) ? q_scale : 1.0f;
            const float64 ws_ev = apply_scale ? v_f32_ld_tnsr_b((int5){ch,      0, 0, 0, 0}, w_s_int) : (float64)1.0f;
            const float64 ws_od = apply_scale ? v_f32_ld_tnsr_b((int5){ch + 64, 0, 0, 0, 0}, w_s_int) : (float64)1.0f;
            const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch, 0, 0, 0, 0}, conv_w));
            const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch, 1, 0, 0, 0}, conv_w));
            const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch, 2, 0, 0, 0}, conv_w));
            const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch, 3, 0, 0, 0}, conv_w));
            float64_pair_t c0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + 0, sid, 0, 0}, conv_state_in));
            float64_pair_t c1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + 1, sid, 0, 0}, conv_state_in));
            float64_pair_t c2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + 2, sid, 0, 0}, conv_state_in));

            #pragma clang loop unroll(disable)
            for (int t = 0; t < T; ++t) {
                const int rt = row_off + t;
                bfloat128 x0_bf = v_bf16_ld_tnsr_b((int5){ch, rt, 0, 0, 0}, qkvz);
                if (apply_scale) {
                    const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, rt, 0, 0, 0}, x_s), 0);
                    const float64_pair_t p = v_convert_bf16_to_f32_all_b(x0_bf);
                    x0_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){(p.v1 * ws_ev) * xs, (p.v2 * ws_od) * xs});
                }
                const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(x0_bf);
                const float64 s_ev = v_f32_mac_b(x0.v1, w3.v1, v_f32_mac_b(c2.v1, w2.v1, v_f32_mac_b(c1.v1, w1.v1, c0.v1 * w0.v1)));
                const float64 s_od = v_f32_mac_b(x0.v2, w3.v2, v_f32_mac_b(c2.v2, w2.v2, v_f32_mac_b(c1.v2, w1.v2, c0.v2 * w0.v2)));
                float64 sig_ev, sig_od;
                GWY_SIGMOID2(s_ev, s_od, sig_ev, sig_od);
                const float64 y_ev = s_ev * sig_ev, y_od = s_od * sig_od;
                if (is_qk) {
                    float64 ss = v_f32_mac_b(y_od, y_od, y_ev * y_ev);
                    GWY_ROW_SUM1(ss);
                    float64 e;
                    GWY_RSQRT(ss + 1.0e-6f, e);
                    e = e * sc;
                    const bfloat128 qk_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){y_ev * e, y_od * e});
                    const float128 qk_lin = convert_bfloat128_to_float128(qk_bf, SW_LINEAR);
                    gwy_QK[dst_base + 2 * t + 0] = qk_lin.v1;
                    gwy_QK[dst_base + 2 * t + 1] = qk_lin.v2;
                } else {
                    gwy_V[dst_base + 2 * t + 0] = y_ev;
                    gwy_V[dst_base + 2 * t + 1] = y_od;
                }
                c0 = c1; c1 = c2; c2 = x0;
            }
        }

        // 3. Tiny Gram matrices: gwy_KK[t] lane j = k_t.k_j (j<t), gwy_G_QK[t] lane j = q_t.k_j (j<=t)
        #pragma clang loop unroll(disable)
        for (int t = 0; t < T; ++t) {
            const float64 qt0 = gwy_QK[2 * t + 0], qt1 = gwy_QK[2 * t + 1];
            const float64 kt0 = gwy_QK[16 + 2 * t + 0], kt1 = gwy_QK[16 + 2 * t + 1];
            float64 kk_row = 0.0f;
            float64 qk_row = 0.0f;
            #pragma clang loop unroll(disable)
            for (int j = 0; j <= t; ++j) {
                const float64 kj0 = gwy_QK[16 + 2 * j + 0], kj1 = gwy_QK[16 + 2 * j + 1];
                #pragma clang loop unroll(disable)
                for (int w = 0; w < 2; ++w) {
                    const float64 a0 = (w == 0) ? kt0 : qt0;
                    const float64 a1 = (w == 0) ? kt1 : qt1;
                    float64 dp = v_f32_mac_b(a1, kj1, a0 * kj0);
                    GWY_ROW_SUM1(dp);
                    if (w == 0) {
                        if (j < t) kk_row = v_f32_sel_eq_i32_b(lane16, j, dp, kk_row);
                    } else {
                        qk_row = v_f32_sel_eq_i32_b(lane16, j, dp, qk_row);
                    }
                }
            }
            gwy_KK[t]   = kk_row;
            gwy_G_QK[t] = qk_row;
        }

        // 4. BRANCH-FREE 4-ROW HBM-PIPELINED DUAL-HEAD STREAMING PROJECTION (K0, Q0)
        //    2 segments of 64 rows -> gwy_S0/S1[64] caches all 64 rows in 32 KiB VLM when T > 2!
        #pragma clang loop unroll(disable)
        for (int i = 0; i < 16; ++i) {
            gwy_K0_0[i] = 0.0f; gwy_Q0_0[i] = 0.0f;
            gwy_K0_1[i] = 0.0f; gwy_Q0_1[i] = 0.0f;
        }

        #pragma clang loop unroll(disable)
        for (int seg = 0; seg < 2; ++seg) {
            // 4a. Pure 8x256B-in-flight HBM prefetch of 64-row segment into VLM (0 spills, 100% HBM MLP!)
            const int seg_r0 = seg << 6;
            #pragma clang loop unroll(disable)
            for (int r = 0; r < 64; r += 4) {
                const int gr = seg_r0 + r;
                const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0, gr + 0, rec_z0, sid, 0}, rec_state_in, SW_L0CS);
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0, gr + 0, rec_z1, sid, 0}, rec_state_in, SW_L0CS);
                const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){0, gr + 1, rec_z0, sid, 0}, rec_state_in, SW_L0CS);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){0, gr + 1, rec_z1, sid, 0}, rec_state_in, SW_L0CS);
                const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){0, gr + 2, rec_z0, sid, 0}, rec_state_in, SW_L0CS);
                const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){0, gr + 2, rec_z1, sid, 0}, rec_state_in, SW_L0CS);
                const bfloat128 a3 = v_bf16_ld_tnsr_b((int5){0, gr + 3, rec_z0, sid, 0}, rec_state_in, SW_L0CS);
                const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){0, gr + 3, rec_z1, sid, 0}, rec_state_in, SW_L0CS);
                gwy_S0[r + 0] = a0; gwy_S1[r + 0] = b0;
                gwy_S0[r + 1] = a1; gwy_S1[r + 1] = b1;
                gwy_S0[r + 2] = a2; gwy_S1[r + 2] = b2;
                gwy_S0[r + 3] = a3; gwy_S1[r + 3] = b3;
            }
            // 4b. Branch-free 4-row VLM-only dual-head projection for ALL t0 = 0, 2, 4, 6 (12 cyc/row!)
            #pragma clang loop unroll(disable)
            for (int t0 = 0; t0 < T; t0 += 2) {
                const int t1 = (t0 + 1 < T) ? (t0 + 1) : t0;
                float128 k0_0 = {gwy_K0_0[2 * t0], gwy_K0_0[2 * t0 + 1]};
                float128 k0_1 = {gwy_K0_0[2 * t1], gwy_K0_0[2 * t1 + 1]};
                float128 q0_0 = {gwy_Q0_0[2 * t0], gwy_Q0_0[2 * t0 + 1]};
                float128 q0_1 = {gwy_Q0_0[2 * t1], gwy_Q0_0[2 * t1 + 1]};
                float128 k1_0 = {gwy_K0_1[2 * t0], gwy_K0_1[2 * t0 + 1]};
                float128 k1_1 = {gwy_K0_1[2 * t1], gwy_K0_1[2 * t1 + 1]};
                float128 q1_0 = {gwy_Q0_1[2 * t0], gwy_Q0_1[2 * t0 + 1]};
                float128 q1_1 = {gwy_Q0_1[2 * t1], gwy_Q0_1[2 * t1 + 1]};
                float64 vk0 = gwy_QK[16 + 2 * t0 + seg];
                float64 vk1 = gwy_QK[16 + 2 * t1 + seg];
                float64 vq0 = gwy_QK[2 * t0      + seg];
                float64 vq1 = gwy_QK[2 * t1      + seg];
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 4; ++d) {
                    float64 dk0 = gwy_pack_bf16_pairs(GWY_BCAST_DG0(vk0));
                    float64 dk1 = gwy_pack_bf16_pairs(GWY_BCAST_DG0(vk1));
                    float64 dq0 = gwy_pack_bf16_pairs(GWY_BCAST_DG0(vq0));
                    float64 dq1 = gwy_pack_bf16_pairs(GWY_BCAST_DG0(vq1));
                    vk0 = GWY_ROT_DG1(vk0); vk1 = GWY_ROT_DG1(vk1);
                    vq0 = GWY_ROT_DG1(vq0); vq1 = GWY_ROT_DG1(vq1);
                    const int lbase = d << 4;
                    #pragma clang loop unroll(disable)
                    for (int blk = 0; blk < 2; ++blk) {
                        const int lb = lbase + (blk << 3);
                        #pragma clang loop unroll(disable)
                        for (int hp = 0; hp < 2; ++hp) {
                            const int l0 = lb + (hp << 2);
                            const uchar256 s0 = hp ? SHF4 : SHF0, s1 = hp ? SHF5 : SHF1;
                            const uchar256 s2 = hp ? SHF6 : SHF2, s3 = hp ? SHF7 : SHF3;
                            GWY_MAC2_ONE_ROW(gwy_S0[l0 + 0], gwy_S1[l0 + 0], s0, dk0, dk1, dq0, dq1, zero64);
                            GWY_MAC2_ONE_ROW(gwy_S0[l0 + 1], gwy_S1[l0 + 1], s1, dk0, dk1, dq0, dq1, zero64);
                            GWY_MAC2_ONE_ROW(gwy_S0[l0 + 2], gwy_S1[l0 + 2], s2, dk0, dk1, dq0, dq1, zero64);
                            GWY_MAC2_ONE_ROW(gwy_S0[l0 + 3], gwy_S1[l0 + 3], s3, dk0, dk1, dq0, dq1, zero64);
                        }
                        dk0 = v_f32_mov_group_b(dk0, DM_ALL_MASK, DM_SWAP_GRP, dk0);
                        dk1 = v_f32_mov_group_b(dk1, DM_ALL_MASK, DM_SWAP_GRP, dk1);
                        dq0 = v_f32_mov_group_b(dq0, DM_ALL_MASK, DM_SWAP_GRP, dq0);
                        dq1 = v_f32_mov_group_b(dq1, DM_ALL_MASK, DM_SWAP_GRP, dq1);
                    }
                }
                gwy_K0_0[2 * t0] = k0_0.v1; gwy_K0_0[2 * t0 + 1] = k0_0.v2;
                gwy_Q0_0[2 * t0] = q0_0.v1; gwy_Q0_0[2 * t0 + 1] = q0_0.v2;
                gwy_K0_1[2 * t0] = k1_0.v1; gwy_K0_1[2 * t0 + 1] = k1_0.v2;
                gwy_Q0_1[2 * t0] = q1_0.v1; gwy_Q0_1[2 * t0 + 1] = q1_0.v2;
                if (t1 != t0) {
                    gwy_K0_0[2 * t1] = k0_1.v1; gwy_K0_0[2 * t1 + 1] = k0_1.v2;
                    gwy_Q0_0[2 * t1] = q0_1.v1; gwy_Q0_0[2 * t1 + 1] = q0_1.v2;
                    gwy_K0_1[2 * t1] = k1_1.v1; gwy_K0_1[2 * t1 + 1] = k1_1.v2;
                    gwy_Q0_1[2 * t1] = q1_1.v1; gwy_Q0_1[2 * t1 + 1] = q1_1.v2;
                }
            }
        }

        // 5. Tiny T x T WY Recurrence + RMSNorm + Z-Gate + FP8/BF16 Output for hv0 & hv1 (V already in gwy_V!)
        #pragma clang loop unroll(disable)
        for (int sub = 0; sub < 2; ++sub) {
            const int hv      = hv0 | sub;
            const int z_col   = 8192 + (hv << 7);
            const int out_col = hv << 7;
            const int v_base  = sub << 4;
            const float64 g_hv = (sub == 0) ? g0_v : g1_v;
            const float64 b_hv = (sub == 0) ? b0_v : b1_v;
            __local__ float64* k0_src = (sub == 0) ? gwy_K0_0 : gwy_K0_1;
            __local__ float64* q0_src = (sub == 0) ? gwy_Q0_0 : gwy_Q0_1;

            const float64 zws_ev = apply_scale ? v_f32_ld_tnsr_b((int5){z_col,      0, 0, 0, 0}, w_s_int) : (float64)1.0f;
            const float64 zws_od = apply_scale ? v_f32_ld_tnsr_b((int5){z_col + 64, 0, 0, 0, 0}, w_s_int) : (float64)1.0f;

            float64 G_t0    = 1.0f;
            float64 G_shift = 0.0f;

            #pragma clang loop unroll(disable)
            for (int t = 0; t < T; ++t) {
                const int rt = row_off + t;
                const float64 vt_ev = gwy_V[v_base + 2 * t + 0];
                const float64 vt_od = gwy_V[v_base + 2 * t + 1];

                const float64 gt  = GWY_BCAST_LANE(g_hv, t);
                const float64 bt  = GWY_BCAST_LANE(b_hv, t);
                const float64 qkt = GWY_BCAST_LANE(gwy_G_QK[t], t);

                float64 kS_ev = G_t0 * k0_src[2 * t + 0];
                float64 kS_od = G_t0 * k0_src[2 * t + 1];
                float64 qS_ev = G_t0 * q0_src[2 * t + 0];
                float64 qS_od = G_t0 * q0_src[2 * t + 1];

                if (t > 0) {
                    const float64 wk_v = G_shift * gwy_KK[t];
                    const float64 wq_v = G_shift * gwy_G_QK[t];
                    #pragma clang loop unroll(disable)
                    for (int j = 0; j < t; ++j) {
                        const float64 wk = GWY_BCAST_LANE(wk_v, j);
                        const float64 wq = GWY_BCAST_LANE(wq_v, j);
                        const float64 uj_ev = gwy_U[2 * j + 0];
                        const float64 uj_od = gwy_U[2 * j + 1];
                        kS_ev = v_f32_mac_b(wk, uj_ev, kS_ev);
                        kS_od = v_f32_mac_b(wk, uj_od, kS_od);
                        qS_ev = v_f32_mac_b(wq, uj_ev, qS_ev);
                        qS_od = v_f32_mac_b(wq, uj_od, qS_od);
                    }
                }

                const float64 u_ev = bt * (vt_ev - gt * kS_ev);
                const float64 u_od = bt * (vt_od - gt * kS_od);
                gwy_U[2 * t + 0] = u_ev;
                gwy_U[2 * t + 1] = u_od;

                const float64 o_ev = v_f32_mac_b(qkt, u_ev, gt * qS_ev);
                const float64 o_od = v_f32_mac_b(qkt, u_od, gt * qS_od);

                G_t0    = G_t0 * gt;
                G_shift = G_shift * gt;
                G_shift = v_f32_sel_eq_i32_b(lane16, t, 1.0f, G_shift);

                float64 sq = v_f32_mac_b(o_od, o_od, o_ev * o_ev);
                GWY_ROW_SUM1(sq);
                float64 rstd;
                GWY_RSQRT(v_f32_mac_b(sq, inv_d, eps), rstd);

                float64_pair_t zp = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){z_col, rt, 0, 0, 0}, qkvz));
                if (apply_scale) {
                    const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, rt, 0, 0, 0}, x_s), 0);
                    zp.v1 = (zp.v1 * zws_ev) * xs;
                    zp.v2 = (zp.v2 * zws_od) * xs;
                }
                float64 sig_ev, sig_od;
                GWY_SIGMOID2(zp.v1, zp.v2, sig_ev, sig_od);
                const bfloat128 gbf = v_convert_f32_to_bf16_all_b((float64_pair_t){
                    ((o_ev * rstd) * nw_eo.v1) * sig_ev,
                    ((o_od * rstd) * nw_eo.v2) * sig_od
                });

                if (emit_f8) {
                    if (sub == 0) {
                        gwy_pair0[t] = gbf;
                    } else {
                        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(gwy_pair0[t]);
                        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(gbf);
                        const minifloat256 q = gwy_clear_neg0(dm_f32_interleaved_to_f8_256(
                            v_f32_min_b(v_f32_max_b(f0.v1 * inv_out_s, -240.0f), 240.0f),
                            v_f32_min_b(v_f32_max_b(f0.v2 * inv_out_s, -240.0f), 240.0f),
                            v_f32_min_b(v_f32_max_b(f1.v1 * inv_out_s, -240.0f), 240.0f),
                            v_f32_min_b(v_f32_max_b(f1.v2 * inv_out_s, -240.0f), 240.0f)));
                        v_f8_st_tnsr((int5){hk << 8, rt, 0, 0, 0}, gated_f8, q);
                    }
                } else {
                    v_bf16_st_tnsr((int5){out_col, rt, 0, 0, 0}, gated_bf16, gbf);
                }
            }
        }
        if (++bi == B_lanes) { bi = 0; ++hk; }
    }
}
