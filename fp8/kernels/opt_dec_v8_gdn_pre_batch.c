// SPDX-License-Identifier: Apache-2.0
// Decode V8.9 Kernel 1/2 (L1I-Tiny <16 KiB, 96-Item Balanced 24-TPC, 4-Way Q4_BF16_SIG4):
//   Batched GDN Pre-Pass: Computes (g_exp, beta) -> SRAM `gb_out`, and in-place FP8-Descale +
//   Conv1d + 4-Way BF16-LUT SiLU + 4-Way Q/K L2-Norm + Z-Sigmoid into SRAM `qkvz`, plus
//   pre-descaled `conv_save` (HBM) and `K` log into `gdn_log`!
//
// Tensors (13 <= 16 TPC limit, dim 0 fastest):
//   0  qkvz        BF16 [12288, B*T]     (SRAM: read + in-place overwrite with Q_n, K_n, V_silu, Z_sig!)
//   1  ab          BF16 [64, B*T]        (SRAM)
//   2  conv_state  BF16 [8192, 90, max_slots] (HBM)
//   3  conv_w      BF16 [8192, 4]        (SRAM pinned)
//   4  neg_exp_A   F32  [32]             (SRAM pinned)
//   5  dt_bias     F32  [32]             (SRAM pinned)
//   6  x_s         F32  [64, B*T]        (SRAM)
//   7  w_s_int     F32  [12288]          (SRAM pinned)
//   8  conv_save   BF16 [8192, B*T]      (HBM: pre-descaled QKV[0..8191] for conv_commit!)
//   9  gb_out      F32  [64, B*T]        (SRAM: [0..31]=g_exp, [32..63]=beta)
//  10  slot_ids    I32  [16]             (SRAM)
//  11  lazy_meta   I32  [16]             (SRAM: (log_cur << 8) | pending_a)
//  12  gdn_log     F32  [64, 41, 16, 60*max_slots] (HBM: writes K_bf at row 1+t for wr_bank)
// SRFs (5): S0 int T_slot, S1 int gdn_layer_i, S2 int B_lanes, S3 int max_slots, S4 int flags (unused)
// Index space: dim 1 = item in [0 .. 96) on 24 TPCs (exact 4 items/core, ZERO tail wave!).
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut.h"

__local__ float64   gp_se[8];
__local__ float64   gp_so[8];
__local__ bfloat128 gp_zb[8];
__local__ uchar256  gp_shfc[3];

static inline float64 gp_exp2_deg4(float64 t) {
    const int64 nn = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 ff = t - v_convert_i32_to_f32_b(nn, 0);
    float64 pp = v_f32_mac_b(ff, (float64)0.0096181291f, (float64)0.0555041087f);
    pp = v_f32_mac_b(pp, ff, (float64)0.2402265070f);
    pp = v_f32_mac_b(pp, ff, (float64)0.6931471806f);
    pp = v_f32_mac_b(pp, ff, (float64)1.0f);
    const int64 bb = (nn + 127) << 23;
    return pp * (*((const float64*)&bb));
}

#define GP_ROW_SUM4(A, B, C, D) do {                                                              \
    const float64 _z = 0.0f;                                                                      \
    (A) += v_f32_mov_dual_group_all_b((A), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _z);               \
    (B) += v_f32_mov_dual_group_all_b((B), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _z);               \
    (C) += v_f32_mov_dual_group_all_b((C), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _z);               \
    (D) += v_f32_mov_dual_group_all_b((D), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _z);               \
    (A) += v_f32_mov_dual_group_all_b((A), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _z);               \
    (B) += v_f32_mov_dual_group_all_b((B), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _z);               \
    (C) += v_f32_mov_dual_group_all_b((C), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _z);               \
    (D) += v_f32_mov_dual_group_all_b((D), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _z);               \
    (A) += v_f32_mov_group_b((A), DM_ALL_MASK, DM_SWAP_GRP, _z);                                  \
    (B) += v_f32_mov_group_b((B), DM_ALL_MASK, DM_SWAP_GRP, _z);                                  \
    (C) += v_f32_mov_group_b((C), DM_ALL_MASK, DM_SWAP_GRP, _z);                                  \
    (D) += v_f32_mov_group_b((D), DM_ALL_MASK, DM_SWAP_GRP, _z);                                  \
    _Pragma("clang loop unroll(disable)")                                                         \
    for (int _rs = 0; _rs < 3; ++_rs) {                                                           \
        const uchar256 _sh = gp_shfc[_rs];                                                        \
        (A) += v_f32_shuffle_b((A), _sh, 0, _z);                                                  \
        (B) += v_f32_shuffle_b((B), _sh, 0, _z);                                                  \
        (C) += v_f32_shuffle_b((C), _sh, 0, _z);                                                  \
        (D) += v_f32_shuffle_b((D), _sh, 0, _z);                                                  \
    }                                                                                             \
} while (0)

#define GP_RSQRT4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                            \
    float64 _e0 = as_float64((int64)0x5f375a86 - (as_int64((V0)) >> 1));                          \
    float64 _e1 = as_float64((int64)0x5f375a86 - (as_int64((V1)) >> 1));                          \
    float64 _e2 = as_float64((int64)0x5f375a86 - (as_int64((V2)) >> 1));                          \
    float64 _e3 = as_float64((int64)0x5f375a86 - (as_int64((V3)) >> 1));                          \
    const float64 _h0 = (V0) * (-0.5f), _h1 = (V1) * (-0.5f);                                     \
    const float64 _h2 = (V2) * (-0.5f), _h3 = (V3) * (-0.5f);                                     \
    _Pragma("clang loop unroll(disable)")                                                         \
    for (int _nr = 0; _nr < 2; ++_nr) {                                                           \
        _e0 = _e0 * v_f32_mac_b(_h0, _e0 * _e0, (float64)1.5f);                                   \
        _e1 = _e1 * v_f32_mac_b(_h1, _e1 * _e1, (float64)1.5f);                                   \
        _e2 = _e2 * v_f32_mac_b(_h2, _e2 * _e2, (float64)1.5f);                                   \
        _e3 = _e3 * v_f32_mac_b(_h3, _e3 * _e3, (float64)1.5f);                                   \
    }                                                                                             \
    (O0) = _e0; (O1) = _e1; (O2) = _e2; (O3) = _e3;                                               \
} while (0)

void main(tensor qkvz, tensor ab, tensor conv_state, tensor conv_w,
          tensor neg_exp_A, tensor dt_bias, tensor x_s, tensor w_s_int,
          tensor conv_save, tensor gb_out, tensor slot_ids, tensor lazy_meta, tensor gdn_log,
          int T_slot, int gdn_layer_i, int B_lanes, int max_slots, int flags) {
    cache_invalidate(SW_D);
    (void)flags;

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int T           = T_slot;
    const int T_total     = B_lanes * T;
    const int gi_conv_off = gdn_layer_i * 3;
    const int gi_log_off  = gdn_layer_i * max_slots;
    const float q_scale   = 0.08838834764831845f;

    const uint64 lid = read_lane_id_4b_b();
    const int64  lid_i = (int64)lid;
    const uint64 l8 = lid & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    gp_shfc[0] = *((const uchar256*)&c4_u);
    gp_shfc[1] = *((const uchar256*)&c2_u);
    gp_shfc[2] = *((const uchar256*)&c1_u);

    bfloat128 sig_tc0, sig_tc1;
    Q4_BF16_SIG_INIT(sig_tc0, sig_tc1);
    const bfloat128 sig_k256 = (bfloat128)(bf16)256.0f;

    const float64 neg_a = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, neg_exp_A);
    const float64 dt_b  = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, dt_bias);

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        // Piggyback (g_exp, beta) across items 0..T_total-1 (loop handles T_total > 96 e.g. B=16 K=7!)
#pragma clang loop unroll(disable)
        for (int gb_row = item; gb_row < T_total; gb_row += 96) {
            const float64 ab_lin = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){0, gb_row, 0, 0, 0}, ab), SW_LINEAR).v1;
            const float64 x_sp = ab_lin + dt_b;
            const float64 ax = v_f32_min_b(v_f32_abs_b(x_sp), 87.0f);
            const float64 bc = v_f32_min_b(v_f32_max_b(ab_lin, -87.0f), 87.0f);
            const float64 ev0 = gp_exp2_deg4(v_f32_sel_less_i32_b(lid_i, 32, ax, bc) * (-1.4426950408889634f));
            const float64 d_both = v_f32_sel_less_i32_b(lid_i, 32, (float64)2.0f, (float64)1.0f) + ev0;
            const float64 nd_both = -d_both;
            float64 r_both = as_float64((int64)0x7ef311c3 - as_int64(d_both));
            r_both = r_both * v_f32_mac_b(nd_both, r_both, (float64)2.0f);
            r_both = r_both * v_f32_mac_b(nd_both, r_both, (float64)2.0f);
            const float64 tt = ev0 * r_both;
            const float64 t2 = tt * tt;
            float64 lp = v_f32_mac_b(t2, (float64)0.14285715f, (float64)0.20000000f);
            lp = v_f32_mac_b(lp, t2, (float64)0.33333334f);
            lp = v_f32_mac_b(lp, t2, (float64)1.0f);
            const float64 sp = v_f32_mac_b(2.0f * tt, lp, v_f32_max_b(x_sp, 0.0f));
            const float64 g_c = v_f32_max_b(neg_a * sp, -87.0f);
            const float64 g_exp = gp_exp2_deg4(g_c * 1.4426950408889634f);
            const float64 gb = v_f32_sel_less_i32_b(lid_i, 32, g_exp, r_both);
            v_f32_st_tnsr((int5){0, gb_row, 0, 0, 0}, gb_out, gb);
        }

        const int is_qk = (item < 32);
        const int is_k  = (item >= 16) && (item < 32);
        const int is_z  = (item >= 64);
        const int hk    = item & 15;
        const int ch    = item << 7;
        const float sc  = (item < 16) ? q_scale : 1.0f;

        // Hoist per-channel scale & conv weights ONCE across ALL B slots!
        const float64 ws_ev = v_f32_ld_tnsr_b((int5){ch,      0, 0, 0, 0}, w_s_int);
        const float64 ws_od = v_f32_ld_tnsr_b((int5){ch + 64, 0, 0, 0, 0}, w_s_int);
        float64_pair_t cw0 = {0.0f, 0.0f}, cw1 = {0.0f, 0.0f}, cw2 = {0.0f, 0.0f}, cw3 = {0.0f, 0.0f};
        if (!is_z) {
            const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){ch, 0, 0, 0, 0}, conv_w);
            const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){ch, 1, 0, 0, 0}, conv_w);
            const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){ch, 2, 0, 0, 0}, conv_w);
            const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){ch, 3, 0, 0, 0}, conv_w);
            cw0 = v_convert_bf16_to_f32_all_b(b0);
            cw1 = v_convert_bf16_to_f32_all_b(b1);
            cw2 = v_convert_bf16_to_f32_all_b(b2);
            cw3 = v_convert_bf16_to_f32_all_b(b3);
        }

#pragma clang loop unroll(disable)
        for (int bi = 0; bi < B_lanes; ++bi) {
            const int row_off = bi * T;
            if (is_z) {
                // Z-gate: descale -> 4-way Q4_BF16_SIG4 -> in-place SRAM store!
#pragma clang loop unroll(disable)
                for (int t = 0; t < T; ++t) {
                    const int rt = row_off + t;
                    const float64_pair_t p = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch, rt, 0, 0, 0}, qkvz));
                    const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, rt, 0, 0, 0}, x_s), 0);
                    gp_zb[t] = v_convert_f32_to_bf16_all_b((float64_pair_t){(p.v1 * ws_ev) * xs, (p.v2 * ws_od) * xs});
                }
#pragma clang loop unroll(disable)
                for (int t0 = 0; t0 < T; t0 += 4) {
                    const int t1 = (t0 + 1 < T) ? (t0 + 1) : t0;
                    const int t2 = (t0 + 2 < T) ? (t0 + 2) : t0;
                    const int t3 = (t0 + 3 < T) ? (t0 + 3) : t0;
                    bfloat128 q0, q1, q2, q3;
                    Q4_BF16_SIG4(gp_zb[t0], gp_zb[t1], gp_zb[t2], gp_zb[t3], sig_tc0, sig_tc1, sig_k256, (bf16)0.5f, q0, q1, q2, q3);
                    v_bf16_st_tnsr((int5){ch, row_off + t0, 0, 0, 0}, qkvz, q0);
                    if (t0 + 1 < T) v_bf16_st_tnsr((int5){ch, row_off + t1, 0, 0, 0}, qkvz, q1);
                    if (t0 + 2 < T) v_bf16_st_tnsr((int5){ch, row_off + t2, 0, 0, 0}, qkvz, q2);
                    if (t0 + 3 < T) v_bf16_st_tnsr((int5){ch, row_off + t3, 0, 0, 0}, qkvz, q3);
                }
                continue;
            }

            const int sid = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, slot_ids));
            const bfloat128 cs0 = v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + 0, sid, 0, 0}, conv_state, SW_L0CS);
            const bfloat128 cs1 = v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + 1, sid, 0, 0}, conv_state, SW_L0CS);
            const bfloat128 cs2 = v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + 2, sid, 0, 0}, conv_state, SW_L0CS);
            float64_pair_t c0 = v_convert_bf16_to_f32_all_b(cs0);
            float64_pair_t c1 = v_convert_bf16_to_f32_all_b(cs1);
            float64_pair_t c2 = v_convert_bf16_to_f32_all_b(cs2);

#pragma clang loop unroll(disable)
            for (int t = 0; t < T; ++t) {
                const int rt = row_off + t;
                const float64_pair_t p = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch, rt, 0, 0, 0}, qkvz));
                const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, rt, 0, 0, 0}, x_s), 0);
                const bfloat128 x0_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){(p.v1 * ws_ev) * xs, (p.v2 * ws_od) * xs});
                v_bf16_st_tnsr((int5){ch, rt, 0, 0, 0}, conv_save, x0_bf);
                const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(x0_bf);
                const float64 se = v_f32_mac_b(x0.v1, cw3.v1, v_f32_mac_b(c2.v1, cw2.v1, v_f32_mac_b(c1.v1, cw1.v1, c0.v1 * cw0.v1)));
                const float64 so = v_f32_mac_b(x0.v2, cw3.v2, v_f32_mac_b(c2.v2, cw2.v2, v_f32_mac_b(c1.v2, cw1.v2, c0.v2 * cw0.v2)));
                c0 = c1; c1 = c2; c2 = x0;
                gp_se[t] = se;
                gp_so[t] = so;
                gp_zb[t] = v_convert_f32_to_bf16_all_b((float64_pair_t){se, so});
            }

            int wr_bank = 0;
            if (is_k) {
                const int lmeta = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, lazy_meta));
                const int log_cur = (lmeta >> 8) & 1;
                wr_bank = (((gi_log_off + sid) << 1) | log_cur) ^ 1;
            }

            // 4-Way Interleaved Q4_BF16_SIG4 + 4-Way Interleaved Q/K L2-Norm!
#pragma clang loop unroll(disable)
            for (int t0 = 0; t0 < T; t0 += 4) {
                const int t1 = (t0 + 1 < T) ? (t0 + 1) : t0;
                const int t2 = (t0 + 2 < T) ? (t0 + 2) : t0;
                const int t3 = (t0 + 3 < T) ? (t0 + 3) : t0;
                bfloat128 q0, q1, q2, q3;
                Q4_BF16_SIG4(gp_zb[t0], gp_zb[t1], gp_zb[t2], gp_zb[t3], sig_tc0, sig_tc1, sig_k256, (bf16)0.5f, q0, q1, q2, q3);
                const float64_pair_t sp0 = v_convert_bf16_to_f32_all_b(q0);
                const float64_pair_t sp1 = v_convert_bf16_to_f32_all_b(q1);
                const float64_pair_t sp2 = v_convert_bf16_to_f32_all_b(q2);
                const float64_pair_t sp3 = v_convert_bf16_to_f32_all_b(q3);
                const float64 y0e = gp_se[t0] * sp0.v1, y0o = gp_so[t0] * sp0.v2;
                const float64 y1e = gp_se[t1] * sp1.v1, y1o = gp_so[t1] * sp1.v2;
                const float64 y2e = gp_se[t2] * sp2.v1, y2o = gp_so[t2] * sp2.v2;
                const float64 y3e = gp_se[t3] * sp3.v1, y3o = gp_so[t3] * sp3.v2;

                bfloat128 out0, out1, out2, out3;
                if (is_qk) {
                    float64 ss0 = v_f32_mac_b(y0o, y0o, y0e * y0e);
                    float64 ss1 = v_f32_mac_b(y1o, y1o, y1e * y1e);
                    float64 ss2 = v_f32_mac_b(y2o, y2o, y2e * y2e);
                    float64 ss3 = v_f32_mac_b(y3o, y3o, y3e * y3e);
                    GP_ROW_SUM4(ss0, ss1, ss2, ss3);
                    float64 e0, e1, e2, e3;
                    GP_RSQRT4(ss0 + 1.0e-6f, ss1 + 1.0e-6f, ss2 + 1.0e-6f, ss3 + 1.0e-6f, e0, e1, e2, e3);
                    e0 *= sc; e1 *= sc; e2 *= sc; e3 *= sc;
                    out0 = v_convert_f32_to_bf16_all_b((float64_pair_t){y0e * e0, y0o * e0});
                    out1 = v_convert_f32_to_bf16_all_b((float64_pair_t){y1e * e1, y1o * e1});
                    out2 = v_convert_f32_to_bf16_all_b((float64_pair_t){y2e * e2, y2o * e2});
                    out3 = v_convert_f32_to_bf16_all_b((float64_pair_t){y3e * e3, y3o * e3});
                    if (is_k) {
                        v_f32_st_tnsr((int5){0, 1 + t0, hk, wr_bank, 0}, gdn_log, *((const float64*)&out0));
                        if (t0 + 1 < T) v_f32_st_tnsr((int5){0, 1 + t1, hk, wr_bank, 0}, gdn_log, *((const float64*)&out1));
                        if (t0 + 2 < T) v_f32_st_tnsr((int5){0, 1 + t2, hk, wr_bank, 0}, gdn_log, *((const float64*)&out2));
                        if (t0 + 3 < T) v_f32_st_tnsr((int5){0, 1 + t3, hk, wr_bank, 0}, gdn_log, *((const float64*)&out3));
                    }
                } else {
                    out0 = v_convert_f32_to_bf16_all_b((float64_pair_t){y0e, y0o});
                    out1 = v_convert_f32_to_bf16_all_b((float64_pair_t){y1e, y1o});
                    out2 = v_convert_f32_to_bf16_all_b((float64_pair_t){y2e, y2o});
                    out3 = v_convert_f32_to_bf16_all_b((float64_pair_t){y3e, y3o});
                }
                v_bf16_st_tnsr((int5){ch, row_off + t0, 0, 0, 0}, qkvz, out0);
                if (t0 + 1 < T) v_bf16_st_tnsr((int5){ch, row_off + t1, 0, 0, 0}, qkvz, out1);
                if (t0 + 2 < T) v_bf16_st_tnsr((int5){ch, row_off + t2, 0, 0, 0}, qkvz, out2);
                if (t0 + 3 < T) v_bf16_st_tnsr((int5){ch, row_off + t3, 0, 0, 0}, qkvz, out3);
            }
        }
    }
}
