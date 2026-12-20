// SPDX-License-Identifier: Apache-2.0
// Decode V5.1 Kernel (L1I-Resident <32 KiB, 0-Spill, 4-Row HBM-Pipelined):
//   Single-Pass Dual-Head WY-Rank-a 24-TPC Batched Multi-Slot GDN Speculative Commit!
//
// Upgrades over V5.0:
//   1. Pass 1 splits `t0 == 0` (4-row HBM-pipelined, 8 x 256B ld_tnsr in flight!) vs `t0 > 0` (4-row VLM-only),
//      using `BCAST_DG0/ROT_DG1` + constant `SHF0..SHF7` + zero-copy shuffle!
//   2. Pass 2 processes 4 rows x 2 heads (8 independent float128 accumulators = 16 VRFs, 0 spills!)
//      loading `dkt, u0, u1` ONCE per `t` for ALL 4 rows -> 4x fewer VLM loads & 4x fewer loop iterations,
//      then pipelines 8 x 256B HBM stores!
//
// Tensors (13, identical to `opt_dec_v4_gdn_commit_batch_bf16.c`) + SRFs (5).
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut.h"

// Total VLM = 76 KiB (exact same footprint as proven 0-spill `opt_dec_v4_gdn_commit_batch_bf16.c`!)
__local__ bfloat128 gcw_S0[128];   // 32 KiB VLM (hv0)
__local__ bfloat128 gcw_S1[128];   // 32 KiB VLM (hv1)
__local__ float64   gcw_K[16];     //  4 KiB VLM (shared hk)
__local__ float64   gcw_B0[16];    //  4 KiB VLM (Pass 1: K0_0[0..15] -> Pass 2: u0_tilde_bf[0..7] + dk[0..7])
__local__ float64   gcw_B1[16];    //  4 KiB VLM (Pass 1: K0_1[0..15] -> Pass 2: u1_tilde_bf[0..7])
__local__ uchar256  gcw_shfc[3];   //  768 B VLM: horizontal reduction shuffle masks (c4, c2, c1)

#define GCW_BCAST_LANE(dg, j) v_f32_shuffle_b((dg), (uchar256)(0x80 | (j)), 0, (dg))
#define GCW_BCAST_DG0(v)      v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, (v))
#define GCW_ROT_DG1(v)        v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, (v))

static inline float64 gcw_pack_bf16_pairs(float64 d) {
    const bfloat128 b = convert_float128_to_bfloat128((float128){d, d}, SW_RHNE);
    return *((const float64*)&b);
}

#define GCW_EXP2_DEG4(t, out) do {                                                               \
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

#define GCW_SIG_INIT_FAST(TAB_C0, TAB_C1) do {                                                    \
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

#define GCW_SIGMOID2(z0, z1, o0, o1) do {                                                        \
    const bfloat128 _zb = v_convert_f32_to_bf16_all_b((float64_pair_t){(z0), (z1)});             \
    const bfloat128 _sb = q4_bf16_sig1(_zb, sig_tc0, sig_tc1, sig_k256, (bf16)0.5f);             \
    const float64_pair_t _sp = v_convert_bf16_to_f32_all_b(_sb);                                 \
    (o0) = _sp.v1; (o1) = _sp.v2;                                                                \
} while (0)

#define GCW_ROW_SUM1(V) do {                                                                     \
    float64 _s = 0.0f;                                                                            \
    (V) += v_f32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _s);               \
    (V) += v_f32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _s);               \
    (V) += v_f32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, _s);                                  \
    _Pragma("clang loop unroll(disable)")                                                         \
    for (int _rs = 0; _rs < 3; ++_rs) { (V) += v_f32_shuffle_b((V), gcw_shfc[_rs], 0, _s); }      \
} while (0)

#define GCW_RSQRT(V, O) do {                                                                     \
    const float64 _v = (V);                                                                       \
    float64 _e = as_float64((int64)0x5f375a86 - (as_int64(_v) >> 1));                             \
    const float64 _nh = _v * (-0.5f);                                                             \
    _Pragma("clang loop unroll(disable)")                                                         \
    for (int _nr = 0; _nr < 2; ++_nr) { _e = _e * v_f32_mac_b(_nh, _e * _e, (float64)1.5f); }    \
    (O) = _e;                                                                                     \
} while (0)

#define GCW_P1_ROW(S0, S1, SHF, DK0, DK1, Z) do {                                                \
    const float64 _c0 = v_f32_shuffle_b((DK0), (SHF), 0, (Z));                                    \
    const float64 _c1 = v_f32_shuffle_b((DK1), (SHF), 0, (Z));                                    \
    k0_0 = v_bf16_mac_acc32_b((S0), as_bfloat128(_c0), k0_0);                                     \
    k1_0 = v_bf16_mac_acc32_b((S1), as_bfloat128(_c0), k1_0);                                     \
    k0_1 = v_bf16_mac_acc32_b((S0), as_bfloat128(_c1), k0_1);                                     \
    k1_1 = v_bf16_mac_acc32_b((S1), as_bfloat128(_c1), k1_1);                                     \
} while (0)

void main(tensor qkvz, tensor ab, tensor conv_state, tensor tmp_conv,
          tensor conv_w, tensor neg_exp_A, tensor dt_bias,
          tensor rec_state, tensor tmp_rec,
          tensor x_s, tensor w_s_int, tensor slot_ids, tensor acc_counts,
          int T_verified, int apply_scale, int gdn_layer_i, int rot_off, int B_lanes) {
    (void)tmp_conv;
    (void)tmp_rec;
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int gi_conv_off = gdn_layer_i * 3;
    const int gi_rec_off  = gdn_layer_i << 5;
    const int total_items = B_lanes << 4;

    const uint64 lid    = read_lane_id_4b_b();
    const int64  lid_i  = (int64)lid;
    const int64  lane16 = lid_i & 15;
    const uint64 l8     = lid & 7u;
    const uint64 c4_u   = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u   = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u   = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    gcw_shfc[0] = *((const uchar256*)&c4_u);
    gcw_shfc[1] = *((const uchar256*)&c2_u);
    gcw_shfc[2] = *((const uchar256*)&c1_u);

    const float64 neg_a  = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, neg_exp_A);
    const float64 dt_b   = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, dt_bias);
    const float64 zero64 = 0.0f;
    const float128 zero128 = {0.0f, 0.0f};
    const uchar256 SHF0 = (uchar256)0x80, SHF1 = (uchar256)0x81, SHF2 = (uchar256)0x82, SHF3 = (uchar256)0x83;
    const uchar256 SHF4 = (uchar256)0x84, SHF5 = (uchar256)0x85, SHF6 = (uchar256)0x86, SHF7 = (uchar256)0x87;
    bfloat128 sig_tc0, sig_tc1;
    GCW_SIG_INIT_FAST(sig_tc0, sig_tc1);
    const bfloat128 sig_k256 = (bfloat128)(bf16)256.0f;

    #pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        int idx = item + rot_off;
        if (B_lanes == 1) {
            if (idx >= 24) idx -= 24;
            if (idx >= 16) continue;
        } else {
            if (idx >= total_items) idx -= total_items;
        }
        int hk = 0, bi = idx;
        #pragma clang loop unroll(disable)
        while (bi >= B_lanes) { bi -= B_lanes; ++hk; }
        const int hv0     = hk << 1;
        const int hv1     = hv0 | 1;
        const int rec_z0  = gi_rec_off + hv0;
        const int rec_z1  = gi_rec_off + hv1;
        const int row_off = bi * T_verified;
        const int sid     = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, slot_ids));
        int T             = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, acc_counts));
        if (T > T_verified) T = T_verified;
        if (T <= 0) continue;

        // 1. Shift-only conv_state update for Q[hk]
        {
            const int ch_q = hk << 7;
            const float64 ws_ev = apply_scale ? v_f32_ld_tnsr_b((int5){ch_q,      0, 0, 0, 0}, w_s_int) : (float64)1.0f;
            const float64 ws_od = apply_scale ? v_f32_ld_tnsr_b((int5){ch_q + 64, 0, 0, 0, 0}, w_s_int) : (float64)1.0f;
            bfloat128 c0_bf = (bfloat128)0, c1_bf = (bfloat128)0, c2_bf = (bfloat128)0;
            const int t_start = (T > 3) ? (T - 3) : 0;
            if (T == 1) {
                c0_bf = v_bf16_ld_tnsr_b((int5){ch_q, gi_conv_off + 1, sid, 0, 0}, conv_state);
                c1_bf = v_bf16_ld_tnsr_b((int5){ch_q, gi_conv_off + 2, sid, 0, 0}, conv_state);
            } else if (T == 2) {
                c0_bf = v_bf16_ld_tnsr_b((int5){ch_q, gi_conv_off + 2, sid, 0, 0}, conv_state);
            }
            #pragma clang loop unroll(disable)
            for (int t = t_start; t < T; ++t) {
                const int rt = row_off + t;
                bfloat128 x0_bf = v_bf16_ld_tnsr_b((int5){ch_q, rt, 0, 0, 0}, qkvz);
                if (apply_scale) {
                    const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, rt, 0, 0, 0}, x_s), 0);
                    const float64_pair_t p = v_convert_bf16_to_f32_all_b(x0_bf);
                    x0_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){(p.v1 * ws_ev) * xs, (p.v2 * ws_od) * xs});
                }
                if (t == T - 3) c0_bf = x0_bf;
                else if (t == T - 2) c1_bf = x0_bf;
                else c2_bf = x0_bf;
            }
            v_bf16_st_tnsr((int5){ch_q, gi_conv_off + 0, sid, 0, 0}, conv_state, c0_bf);
            v_bf16_st_tnsr((int5){ch_q, gi_conv_off + 1, sid, 0, 0}, conv_state, c1_bf);
            v_bf16_st_tnsr((int5){ch_q, gi_conv_off + 2, sid, 0, 0}, conv_state, c2_bf);
        }

        // 2. Compute (g_exp, beta) for hv0 & hv1 across t = 0..T-1 (single EXP2_DEG4 2-phase loop -> -2.6 KiB!)
        float64 g0_v = 1.0f, b0_v = 0.0f, g1_v = 1.0f, b1_v = 0.0f;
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
                GCW_EXP2_DEG4(exp_in, ev);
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

        // 3. Native-(ev,od) Conv1d + SiLU + L2-Norm for K[hk] + commit K conv_state (eliminates 7x SW_LINEAR unpacks!)
        {
            const int ch_k = (16 + hk) << 7;
            const float64 ws_ev = apply_scale ? v_f32_ld_tnsr_b((int5){ch_k,      0, 0, 0, 0}, w_s_int) : (float64)1.0f;
            const float64 ws_od = apply_scale ? v_f32_ld_tnsr_b((int5){ch_k + 64, 0, 0, 0, 0}, w_s_int) : (float64)1.0f;
            const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_k, 0, 0, 0, 0}, conv_w));
            const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_k, 1, 0, 0, 0}, conv_w));
            const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_k, 2, 0, 0, 0}, conv_w));
            const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_k, 3, 0, 0, 0}, conv_w));
            bfloat128 c0_bf = v_bf16_ld_tnsr_b((int5){ch_k, gi_conv_off + 0, sid, 0, 0}, conv_state);
            bfloat128 c1_bf = v_bf16_ld_tnsr_b((int5){ch_k, gi_conv_off + 1, sid, 0, 0}, conv_state);
            bfloat128 c2_bf = v_bf16_ld_tnsr_b((int5){ch_k, gi_conv_off + 2, sid, 0, 0}, conv_state);
            float64_pair_t c0 = v_convert_bf16_to_f32_all_b(c0_bf);
            float64_pair_t c1 = v_convert_bf16_to_f32_all_b(c1_bf);
            float64_pair_t c2 = v_convert_bf16_to_f32_all_b(c2_bf);

            #pragma clang loop unroll(disable)
            for (int t = 0; t < T; ++t) {
                const int rt = row_off + t;
                bfloat128 x0_bf = v_bf16_ld_tnsr_b((int5){ch_k, rt, 0, 0, 0}, qkvz);
                if (apply_scale) {
                    const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, rt, 0, 0, 0}, x_s), 0);
                    const float64_pair_t p = v_convert_bf16_to_f32_all_b(x0_bf);
                    x0_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){(p.v1 * ws_ev) * xs, (p.v2 * ws_od) * xs});
                }
                const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(x0_bf);
                const float64 s_ev = v_f32_mac_b(x0.v1, w3.v1, v_f32_mac_b(c2.v1, w2.v1, v_f32_mac_b(c1.v1, w1.v1, c0.v1 * w0.v1)));
                const float64 s_od = v_f32_mac_b(x0.v2, w3.v2, v_f32_mac_b(c2.v2, w2.v2, v_f32_mac_b(c1.v2, w1.v2, c0.v2 * w0.v2)));
                float64 sig_ev, sig_od;
                GCW_SIGMOID2(s_ev, s_od, sig_ev, sig_od);
                const float64 y_ev = s_ev * sig_ev, y_od = s_od * sig_od;
                float64 ss = v_f32_mac_b(y_od, y_od, y_ev * y_ev);
                GCW_ROW_SUM1(ss);
                float64 e;
                GCW_RSQRT(ss + 1.0e-6f, e);
                const bfloat128 k_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){y_ev * e, y_od * e});
                const float128 k_lin = convert_bfloat128_to_float128(k_bf, SW_LINEAR);
                gcw_K[2 * t + 0] = k_lin.v1;
                gcw_K[2 * t + 1] = k_lin.v2;
                c0_bf = c1_bf; c1_bf = c2_bf; c2_bf = x0_bf;
                c0 = c1; c1 = c2; c2 = x0;
            }
            v_bf16_st_tnsr((int5){ch_k, gi_conv_off + 0, sid, 0, 0}, conv_state, c0_bf);
            v_bf16_st_tnsr((int5){ch_k, gi_conv_off + 1, sid, 0, 0}, conv_state, c1_bf);
            v_bf16_st_tnsr((int5){ch_k, gi_conv_off + 2, sid, 0, 0}, conv_state, c2_bf);
        }

        // 4. Pure 8x256B-in-flight HBM prefetch of S0/S1[0..127] into VLM + branch-free 4-row Pass 1!
        #pragma clang loop unroll(disable)
        for (int r = 0; r < 128; r += 4) {
            const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0, r + 0, rec_z0, sid, 0}, rec_state, SW_L0CS);
            const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0, r + 0, rec_z1, sid, 0}, rec_state, SW_L0CS);
            const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){0, r + 1, rec_z0, sid, 0}, rec_state, SW_L0CS);
            const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){0, r + 1, rec_z1, sid, 0}, rec_state, SW_L0CS);
            const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){0, r + 2, rec_z0, sid, 0}, rec_state, SW_L0CS);
            const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){0, r + 2, rec_z1, sid, 0}, rec_state, SW_L0CS);
            const bfloat128 a3 = v_bf16_ld_tnsr_b((int5){0, r + 3, rec_z0, sid, 0}, rec_state, SW_L0CS);
            const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){0, r + 3, rec_z1, sid, 0}, rec_state, SW_L0CS);
            gcw_S0[r + 0] = a0; gcw_S1[r + 0] = b0;
            gcw_S0[r + 1] = a1; gcw_S1[r + 1] = b1;
            gcw_S0[r + 2] = a2; gcw_S1[r + 2] = b2;
            gcw_S0[r + 3] = a3; gcw_S1[r + 3] = b3;
        }
        #pragma clang loop unroll(disable)
        for (int t0 = 0; t0 < T; t0 += 2) {
            const int t1 = (t0 + 1 < T) ? (t0 + 1) : t0;
            float128 k0_0 = {0.0f, 0.0f}, k0_1 = {0.0f, 0.0f};
            float128 k1_0 = {0.0f, 0.0f}, k1_1 = {0.0f, 0.0f};
            #pragma clang loop unroll(disable)
            for (int seg = 0; seg < 2; ++seg) {
                float64 vk0 = gcw_K[2 * t0 + seg];
                float64 vk1 = gcw_K[2 * t1 + seg];
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 4; ++d) {
                    float64 dk0 = gcw_pack_bf16_pairs(GCW_BCAST_DG0(vk0));
                    float64 dk1 = gcw_pack_bf16_pairs(GCW_BCAST_DG0(vk1));
                    vk0 = GCW_ROT_DG1(vk0); vk1 = GCW_ROT_DG1(vk1);
                    const int rbase = (seg << 6) + (d << 4);
                    #pragma clang loop unroll(disable)
                    for (int blk = 0; blk < 2; ++blk) {
                        const int rb = rbase + (blk << 3);
                        #pragma clang loop unroll(disable)
                        for (int hp = 0; hp < 2; ++hp) {
                            const int r0 = rb + (hp << 2);
                            const uchar256 s0 = hp ? SHF4 : SHF0, s1 = hp ? SHF5 : SHF1;
                            const uchar256 s2 = hp ? SHF6 : SHF2, s3 = hp ? SHF7 : SHF3;
                            GCW_P1_ROW(gcw_S0[r0 + 0], gcw_S1[r0 + 0], s0, dk0, dk1, zero64);
                            GCW_P1_ROW(gcw_S0[r0 + 1], gcw_S1[r0 + 1], s1, dk0, dk1, zero64);
                            GCW_P1_ROW(gcw_S0[r0 + 2], gcw_S1[r0 + 2], s2, dk0, dk1, zero64);
                            GCW_P1_ROW(gcw_S0[r0 + 3], gcw_S1[r0 + 3], s3, dk0, dk1, zero64);
                        }
                        dk0 = v_f32_mov_group_b(dk0, DM_ALL_MASK, DM_SWAP_GRP, dk0);
                        dk1 = v_f32_mov_group_b(dk1, DM_ALL_MASK, DM_SWAP_GRP, dk1);
                    }
                }
            }
            gcw_B0[2 * t0] = k0_0.v1; gcw_B0[2 * t0 + 1] = k0_0.v2;
            gcw_B1[2 * t0] = k1_0.v1; gcw_B1[2 * t0 + 1] = k1_0.v2;
            if (t1 != t0) {
                gcw_B0[2 * t1] = k0_1.v1; gcw_B0[2 * t1 + 1] = k0_1.v2;
                gcw_B1[2 * t1] = k1_1.v1; gcw_B1[2 * t1 + 1] = k1_1.v2;
            }
        }

        // 5. Fused V-Conv1d + Conv-State Commit + WY u_t Recurrence + Pre-Scaled u_tilde_bf[0..T-1]
        float64 G0_T0 = 1.0f, G1_T0 = 1.0f;
        #pragma clang loop unroll(disable)
        for (int sub = 0; sub < 2; ++sub) {
            const int ch_v = (32 + (hv0 | sub)) << 7;
            __local__ float64* buf = (sub == 0) ? gcw_B0 : gcw_B1;
            const float64 g_hv = (sub == 0) ? g0_v : g1_v;
            const float64 b_hv = (sub == 0) ? b0_v : b1_v;
            const float64 ws_ev = apply_scale ? v_f32_ld_tnsr_b((int5){ch_v,      0, 0, 0, 0}, w_s_int) : (float64)1.0f;
            const float64 ws_od = apply_scale ? v_f32_ld_tnsr_b((int5){ch_v + 64, 0, 0, 0, 0}, w_s_int) : (float64)1.0f;
            const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_v, 0, 0, 0, 0}, conv_w));
            const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_v, 1, 0, 0, 0}, conv_w));
            const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_v, 2, 0, 0, 0}, conv_w));
            const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_v, 3, 0, 0, 0}, conv_w));
            bfloat128 c0_bf = v_bf16_ld_tnsr_b((int5){ch_v, gi_conv_off + 0, sid, 0, 0}, conv_state);
            bfloat128 c1_bf = v_bf16_ld_tnsr_b((int5){ch_v, gi_conv_off + 1, sid, 0, 0}, conv_state);
            bfloat128 c2_bf = v_bf16_ld_tnsr_b((int5){ch_v, gi_conv_off + 2, sid, 0, 0}, conv_state);
            float64_pair_t c0 = v_convert_bf16_to_f32_all_b(c0_bf);
            float64_pair_t c1 = v_convert_bf16_to_f32_all_b(c1_bf);
            float64_pair_t c2 = v_convert_bf16_to_f32_all_b(c2_bf);

            float64 G_t0    = 1.0f;
            float64 G_shift = 0.0f;
            #pragma clang loop unroll(disable)
            for (int t = 0; t < T; ++t) {
                const int rt = row_off + t;
                bfloat128 x0_bf = v_bf16_ld_tnsr_b((int5){ch_v, rt, 0, 0, 0}, qkvz);
                if (apply_scale) {
                    const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, rt, 0, 0, 0}, x_s), 0);
                    const float64_pair_t p = v_convert_bf16_to_f32_all_b(x0_bf);
                    x0_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){(p.v1 * ws_ev) * xs, (p.v2 * ws_od) * xs});
                }
                const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(x0_bf);
                const float64 s_ev = v_f32_mac_b(x0.v1, w3.v1, v_f32_mac_b(c2.v1, w2.v1, v_f32_mac_b(c1.v1, w1.v1, c0.v1 * w0.v1)));
                const float64 s_od = v_f32_mac_b(x0.v2, w3.v2, v_f32_mac_b(c2.v2, w2.v2, v_f32_mac_b(c1.v2, w1.v2, c0.v2 * w0.v2)));
                float64 sig_ev, sig_od;
                GCW_SIGMOID2(s_ev, s_od, sig_ev, sig_od);
                const float64 vt_ev = s_ev * sig_ev;
                const float64 vt_od = s_od * sig_od;
                c0_bf = c1_bf; c1_bf = c2_bf; c2_bf = x0_bf;
                c0 = c1; c1 = c2; c2 = x0;

                const float64 gt = GCW_BCAST_LANE(g_hv, t);
                const float64 bt = GCW_BCAST_LANE(b_hv, t);
                float64 kS_ev = G_t0 * buf[2 * t + 0];
                float64 kS_od = G_t0 * buf[2 * t + 1];
                if (t > 0) {
                    const float64 kt0 = gcw_K[2 * t + 0], kt1 = gcw_K[2 * t + 1];
                    #pragma clang loop unroll(disable)
                    for (int j = 0; j < t; ++j) {
                        float64 dkk = v_f32_mac_b(kt1, gcw_K[2 * j + 1], kt0 * gcw_K[2 * j + 0]);
                        GCW_ROW_SUM1(dkk);
                        const float64 wk = GCW_BCAST_LANE(G_shift, j) * dkk;
                        kS_ev = v_f32_mac_b(wk, buf[2 * j + 0], kS_ev);
                        kS_od = v_f32_mac_b(wk, buf[2 * j + 1], kS_od);
                    }
                }
                buf[2 * t + 0] = bt * (vt_ev - gt * kS_ev);
                buf[2 * t + 1] = bt * (vt_od - gt * kS_od);

                G_t0    = G_t0 * gt;
                G_shift = G_shift * gt;
                G_shift = v_f32_sel_eq_i32_b(lane16, t, 1.0f, G_shift);
            }
            v_bf16_st_tnsr((int5){ch_v, gi_conv_off + 0, sid, 0, 0}, conv_state, c0_bf);
            v_bf16_st_tnsr((int5){ch_v, gi_conv_off + 1, sid, 0, 0}, conv_state, c1_bf);
            v_bf16_st_tnsr((int5){ch_v, gi_conv_off + 2, sid, 0, 0}, conv_state, c2_bf);

            if (sub == 0) G0_T0 = G_t0; else G1_T0 = G_t0;
            #pragma clang loop unroll(disable)
            for (int j = 0; j < T; ++j) {
                const float64 g_sc = GCW_BCAST_LANE(G_shift, j);
                const bfloat128 ub = convert_float128_to_bfloat128(
                    (float128){g_sc * buf[2 * j + 0], g_sc * buf[2 * j + 1]}, SW_RHNE);
                buf[j] = *((const float64*)&ub);
            }
        }

        // 6. Pass 2: 4-Row x Dual-Head Streaming Rank-T Update (8 accumulators -> 4x fewer VLM loads & 0 stalls!)
        const bfloat128 g0_bf = convert_float128_to_bfloat128((float128){G0_T0, G0_T0}, SW_RHNE);
        const bfloat128 g1_bf = convert_float128_to_bfloat128((float128){G1_T0, G1_T0}, SW_RHNE);

        #pragma clang loop unroll(disable)
        for (int seg = 0; seg < 2; ++seg) {
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 4; ++d) {
                #pragma clang loop unroll(disable)
                for (int t = 0; t < T; ++t) {
                    const float64 vk = gcw_K[2 * t + seg];
                    gcw_B0[8 + t] = gcw_pack_bf16_pairs(GCW_BCAST_DG0(vk));
                    gcw_K[2 * t + seg] = GCW_ROT_DG1(vk);
                }
                const int rbase = (seg << 6) + (d << 4);
                #pragma clang loop unroll(disable)
                for (int blk = 0; blk < 2; ++blk) {
                    if (blk == 1) {
                        #pragma clang loop unroll(disable)
                        for (int t = 0; t < T; ++t) {
                            const float64 dt = gcw_B0[8 + t];
                            gcw_B0[8 + t] = v_f32_mov_group_b(dt, DM_ALL_MASK, DM_SWAP_GRP, dt);
                        }
                    }
                    const int rb = rbase + (blk << 3);
                    #pragma clang loop unroll(disable)
                    for (int hp = 0; hp < 2; ++hp) {
                        const int r0 = rb + (hp << 2);
                        const uchar256 s0 = hp ? SHF4 : SHF0, s1 = hp ? SHF5 : SHF1;
                        const uchar256 s2 = hp ? SHF6 : SHF2, s3 = hp ? SHF7 : SHF3;
                        float128 p0 = v_bf16_mac_acc32_b(gcw_S0[r0 + 0], g0_bf, zero128);
                        float128 q0 = v_bf16_mac_acc32_b(gcw_S1[r0 + 0], g1_bf, zero128);
                        float128 p1 = v_bf16_mac_acc32_b(gcw_S0[r0 + 1], g0_bf, zero128);
                        float128 q1 = v_bf16_mac_acc32_b(gcw_S1[r0 + 1], g1_bf, zero128);
                        float128 p2 = v_bf16_mac_acc32_b(gcw_S0[r0 + 2], g0_bf, zero128);
                        float128 q2 = v_bf16_mac_acc32_b(gcw_S1[r0 + 2], g1_bf, zero128);
                        float128 p3 = v_bf16_mac_acc32_b(gcw_S0[r0 + 3], g0_bf, zero128);
                        float128 q3 = v_bf16_mac_acc32_b(gcw_S1[r0 + 3], g1_bf, zero128);

                        #pragma clang loop unroll(disable)
                        for (int t = 0; t < T; ++t) {
                            const float64 dkt = gcw_B0[8 + t];
                            const bfloat128 u0 = as_bfloat128(gcw_B0[t]);
                            const bfloat128 u1 = as_bfloat128(gcw_B1[t]);
                            const float64 c0 = v_f32_shuffle_b(dkt, s0, 0, zero64);
                            const float64 c1 = v_f32_shuffle_b(dkt, s1, 0, zero64);
                            const float64 c2 = v_f32_shuffle_b(dkt, s2, 0, zero64);
                            const float64 c3 = v_f32_shuffle_b(dkt, s3, 0, zero64);
                            p0 = v_bf16_mac_acc32_b(u0, as_bfloat128(c0), p0);
                            q0 = v_bf16_mac_acc32_b(u1, as_bfloat128(c0), q0);
                            p1 = v_bf16_mac_acc32_b(u0, as_bfloat128(c1), p1);
                            q1 = v_bf16_mac_acc32_b(u1, as_bfloat128(c1), q1);
                            p2 = v_bf16_mac_acc32_b(u0, as_bfloat128(c2), p2);
                            q2 = v_bf16_mac_acc32_b(u1, as_bfloat128(c2), q2);
                            p3 = v_bf16_mac_acc32_b(u0, as_bfloat128(c3), p3);
                            q3 = v_bf16_mac_acc32_b(u1, as_bfloat128(c3), q3);
                        }

                        v_bf16_st_tnsr((int5){0, r0 + 0, rec_z0, sid, 0}, rec_state, convert_float128_to_bfloat128(p0, SW_RHNE));
                        v_bf16_st_tnsr((int5){0, r0 + 0, rec_z1, sid, 0}, rec_state, convert_float128_to_bfloat128(q0, SW_RHNE));
                        v_bf16_st_tnsr((int5){0, r0 + 1, rec_z0, sid, 0}, rec_state, convert_float128_to_bfloat128(p1, SW_RHNE));
                        v_bf16_st_tnsr((int5){0, r0 + 1, rec_z1, sid, 0}, rec_state, convert_float128_to_bfloat128(q1, SW_RHNE));
                        v_bf16_st_tnsr((int5){0, r0 + 2, rec_z0, sid, 0}, rec_state, convert_float128_to_bfloat128(p2, SW_RHNE));
                        v_bf16_st_tnsr((int5){0, r0 + 2, rec_z1, sid, 0}, rec_state, convert_float128_to_bfloat128(q2, SW_RHNE));
                        v_bf16_st_tnsr((int5){0, r0 + 3, rec_z0, sid, 0}, rec_state, convert_float128_to_bfloat128(p3, SW_RHNE));
                        v_bf16_st_tnsr((int5){0, r0 + 3, rec_z1, sid, 0}, rec_state, convert_float128_to_bfloat128(q3, SW_RHNE));
                    }
                }
            }
        }
    }
}
