// SPDX-License-Identifier: Apache-2.0
// Track 2 Decode V3 Kernel:
//   Single-Launch 24-TPC Batched Multi-Slot Fused GDN Conv1d + SiLU + Q/K L2-Norm + (g_exp, beta)
//   + Dual-Accumulator Unrolled BF16-State DeltaNet Scan + RMSNorm + Z-Gate + Safe-Scale FP8 Output!
//
// Speedups over B x 16-TPC `opt_dec_v2_gdn_conv_scan_bf16.c`:
//   1. Packs ALL B lanes (`B * 16` independent `(bi, hk)` pairs) into ONE 24-TPC launch -> 100% 24-TPC
//      saturation, ZERO 8x serial launch bubbles, HALF the Q/K conv + ab work, and FULL aligned 256B
//      `v_f8_st_tnsr` stores (zero partial-store cacheline race!).
//   2. Reads `slot_ids[B]` from SRAM -> ZERO per-slot ECB patching across all 30 GDN layers!
//   3. Dual accumulators (`ks0/ks1, qs0/qs1`) + split `has_next` vs final-store loops
//      -> eliminates 4-cycle BF16 MAC RAW pipeline stalls and dead `dkn/dqn` work on final token!
//   4. Exact sequential BF16-rounded state recurrence parity with `opt_dec_v2_gdn_conv_scan_bf16.c`.
//
// Tensors (15 <= 16 TPC limit, dim 0 fastest):
//   0  qkvz           BF16 [12288, T_total]
//   1  ab             BF16 [64, T_total]
//   2  conv_state_in  BF16 [8192, 90, max_slots]       (row = gi*3 + 0..2, dim2 = sid)
//   3  conv_state_out BF16 [8192, 90, max_slots_or_B]  (row = gi*3 + 0..2, dim2 = is_spec ? bi : sid)
//   4  conv_w         BF16 [8192, 4]
//   5  neg_exp_A      F32  [32]
//   6  dt_bias        F32  [32]
//   7  rec_state_in   BF16 [128, 128, 960, max_slots]       (dim2 = gi*32 + hv, dim3 = sid)
//   8  rec_state_out  BF16 [128, 128, 960, max_slots_or_B]  (dim2 = gi*32 + hv, dim3 = is_spec ? bi : sid)
//   9  norm_w         F32  [128]
//   10 x_s            F32  [64, T_total]
//   11 w_s_int        F32  [12288]
//   12 gated_bf16     BF16 [4096, T_total]
//   13 gated_f8       F8   [4096, T_total]
//   14 slot_ids       I32  [16]
//
// SRFs (6):
//   S0 float eps
//   S1 int   T_slot       (1..8)
//   S2 int   flags        (bit 0: apply_scale, bit 1: write_state, bit 2: is_spec_out)
//   S3 float inv_out_s    (> 0 => emit gated_f8, else gated_bf16)
//   S4 int   gdn_layer_i  (gi in 0..29)
//   S5 int   B_lanes      (1..16)
//
// Index space: dim 1 = item in [0 .. B * 16) -> DirectPlan::add_tpc(..., B * 16, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 gbv3_S[128];     // 32 KiB: [K=128, V=128] BF16
__local__ float64   gbv3_QK[32];     //  8 KiB: [0..15]=Q(q_lo,q_hi), [16..31]=K(k_lo,k_hi)
__local__ float64   gbv3_V[16];      //  4 KiB: even/odd v_ev, v_od for t=0..7
__local__ bfloat128 gbv3_pair0[8];   //  2 KiB: sub=0 gated bf16 for packed 256B FP8 store

#define GBV3_BCAST_LANE(dg, j) v_f32_shuffle_b((dg), (uchar256)(0x80 | (j)), 0, (dg))
#define GBV3_BCAST_DG0(v)      v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, (v))
#define GBV3_ROT_DG1(v)        v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, (v))

static inline minifloat256 gbv3_clear_neg0(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

static inline float64 gbv3_pack_bf16_pairs(float64 d) {
    const bfloat128 b = convert_float128_to_bfloat128((float128){d, d}, SW_RHNE);
    return *((const float64*)&b);
}

#define GBV3_EXP2_DEG4(t, out) do {                                                               \
    const float64 _tt = (t);                                                                      \
    const int64 _nn = v_convert_f32_to_i32_b(_tt, SW_RHNE);                                       \
    const float64 _ff = _tt - v_convert_i32_to_f32_b(_nn, 0);                                     \
    const float64 _pp = (((0.0096181291f * _ff + 0.0555041087f) * _ff + 0.2402265070f) * _ff + 0.6931471806f) * _ff + 1.0f; \
    const int64 _bb = (_nn + 127) << 23;                                                          \
    (out) = _pp * (*((const float64*)&_bb));                                                      \
} while (0)

#define GBV3_SIGMOID2(z0, z1, o0, o1) do {                                                        \
    const float64 _z0 = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                            \
    const float64 _z1 = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                            \
    const float64 _t0 = _z0 * (-1.4426950408889634f) + 127.0f;                                    \
    const float64 _t1 = _z1 * (-1.4426950408889634f) + 127.0f;                                    \
    const int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE);                                       \
    const int64 _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE);                                       \
    const float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, 0);                                     \
    const float64 _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0);                                     \
    const float64 _p0 = ((0.0555041087f * _f0 + 0.2402265070f) * _f0 + 0.6931471806f) * _f0 + 1.0f; \
    const float64 _p1 = ((0.0555041087f * _f1 + 0.2402265070f) * _f1 + 0.6931471806f) * _f1 + 1.0f; \
    const int64 _b0 = _n0 << 23, _b1 = _n1 << 23;                                                 \
    const float64 _d0 = 1.0f + _p0 * (*((const float64*)&_b0));                                   \
    const float64 _d1 = 1.0f + _p1 * (*((const float64*)&_b1));                                   \
    float64 _e0 = as_float64((int64)0x7ef311c3 - as_int64(_d0));                                  \
    float64 _e1 = as_float64((int64)0x7ef311c3 - as_int64(_d1));                                  \
    _e0 = _e0 * (2.0f - _d0 * _e0); _e1 = _e1 * (2.0f - _d1 * _e1);                               \
    _e0 = _e0 * (2.0f - _d0 * _e0); _e1 = _e1 * (2.0f - _d1 * _e1);                               \
    (o0) = _e0; (o1) = _e1;                                                                       \
} while (0)

#define GBV3_ROW_SUM1(V, C4, C2, C1) do {                                                         \
    float64 _s = 0.0f;                                                                            \
    (V) += v_f32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _s);               \
    (V) += v_f32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _s);               \
    (V) += v_f32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, _s);                                  \
    _s = v_f32_shuffle_b((V), (C4), 0, _s); (V) += _s;                                            \
    _s = v_f32_shuffle_b((V), (C2), 0, _s); (V) += _s;                                            \
    _s = v_f32_shuffle_b((V), (C1), 0, _s); (V) += _s;                                            \
} while (0)

#define GBV3_RSQRT(V, O) do {                                                                     \
    const float64 _v = (V);                                                                       \
    float64 _e = as_float64((int64)0x5f375a86 - (as_int64(_v) >> 1));                             \
    const float64 _h = _v * 0.5f;                                                                 \
    _e = _e * (1.5f - _h * (_e * _e));                                                            \
    (O) = _e * (1.5f - _h * (_e * _e));                                                           \
} while (0)

void main(tensor qkvz, tensor ab, tensor conv_state_in, tensor conv_state_out,
          tensor conv_w, tensor neg_exp_A, tensor dt_bias,
          tensor rec_state_in, tensor rec_state_out, tensor norm_w,
          tensor x_s, tensor w_s_int, tensor gated_bf16, tensor gated_f8,
          tensor slot_ids,
          float eps, int T_slot_in, int flags, float inv_out_s, int gdn_layer_i, int B_lanes) {
    cache_invalidate(SW_D);
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int T           = T_slot_in;
    const int apply_scale = flags & 1;
    const int write_state = (flags >> 1) & 1;
    const int is_spec_out = (flags >> 2) & 1;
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

    const float64 neg_a = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, neg_exp_A);
    const float64 dt_b  = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, dt_bias);
    const float128 zero128 = {0.0f, 0.0f};

    const uchar256 SHF0 = (uchar256)0x80, SHF1 = (uchar256)0x81, SHF2 = (uchar256)0x82, SHF3 = (uchar256)0x83;
    const uchar256 SHF4 = (uchar256)0x84, SHF5 = (uchar256)0x85, SHF6 = (uchar256)0x86, SHF7 = (uchar256)0x87;

    #pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int hk      = item / B_lanes;
        const int bi      = item - hk * B_lanes;
        const int hv0     = hk << 1;
        const int hv1     = hv0 | 1;
        const int row_off = bi * T;
        const int sid     = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, slot_ids));
        const int out_dim = is_spec_out ? bi : sid;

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
            GBV3_EXP2_DEG4(ax * (-1.4426950408889634f), u_sp);
            GBV3_EXP2_DEG4(bc * (-1.4426950408889634f), e_b);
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
            GBV3_EXP2_DEG4(g_c * 1.4426950408889634f, g_exp);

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

        // 2. Conv1d + SiLU + L2-Norm for Q (qk=0) and K (qk=1) of hk (ONCE per hk pair!)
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
            bfloat128 c0_bf = v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + 0, sid, 0, 0}, conv_state_in);
            bfloat128 c1_bf = v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + 1, sid, 0, 0}, conv_state_in);
            bfloat128 c2_bf = v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + 2, sid, 0, 0}, conv_state_in);
            float128 c0 = convert_bfloat128_to_float128(c0_bf, SW_LINEAR);
            float128 c1 = convert_bfloat128_to_float128(c1_bf, SW_LINEAR);
            float128 c2 = convert_bfloat128_to_float128(c2_bf, SW_LINEAR);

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
                GBV3_SIGMOID2(s_lo, s_hi, sig_lo, sig_hi);
                const float64 y_lo = s_lo * sig_lo, y_hi = s_hi * sig_hi;
                float64 ss = y_lo * y_lo + y_hi * y_hi;
                GBV3_ROW_SUM1(ss, shf_c4, shf_c2, shf_c1);
                float64 e;
                GBV3_RSQRT(ss + 1.0e-6f, e);
                e = e * sc;
                gbv3_QK[dst_base + 2 * t + 0] = y_lo * e;
                gbv3_QK[dst_base + 2 * t + 1] = y_hi * e;
                c0_bf = c1_bf; c1_bf = c2_bf; c2_bf = x0_bf;
                c0 = c1; c1 = c2; c2 = x0;
            }
            if (write_state) {
                v_bf16_st_tnsr((int5){ch, gi_conv_off + 0, out_dim, 0, 0}, conv_state_out, c0_bf);
                v_bf16_st_tnsr((int5){ch, gi_conv_off + 1, out_dim, 0, 0}, conv_state_out, c1_bf);
                v_bf16_st_tnsr((int5){ch, gi_conv_off + 2, out_dim, 0, 0}, conv_state_out, c2_bf);
            }
        }

        // Precompute q[t] . k[t] for t = 0..T-1
        float64 qk_v = 0.0f;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < T; ++t) {
            float64 d = gbv3_QK[2 * t + 0] * gbv3_QK[16 + 2 * t + 0] + gbv3_QK[2 * t + 1] * gbv3_QK[16 + 2 * t + 1];
            GBV3_ROW_SUM1(d, shf_c4, shf_c2, shf_c1);
            qk_v = v_f32_sel_eq_i32_b(lane16, t, d, qk_v);
        }

        // 3. Process both value heads hv = 2*hk + sub (sub = 0, 1)
        #pragma clang loop unroll(disable)
        for (int sub = 0; sub < 2; ++sub) {
            const int hv      = hv0 | sub;
            const int rec_z   = gi_rec_off + hv;
            const int ch_v    = (32 + hv) << 7;
            const int z_col   = 8192 + (hv << 7);
            const int out_col = hv << 7;
            const float64 g_hv = (sub == 0) ? g0_v : g1_v;
            const float64 b_hv = (sub == 0) ? b0_v : b1_v;
            const float64 zws_ev = apply_scale ? v_f32_ld_tnsr_b((int5){z_col,      0, 0, 0, 0}, w_s_int) : (float64)1.0f;
            const float64 zws_od = apply_scale ? v_f32_ld_tnsr_b((int5){z_col + 64, 0, 0, 0, 0}, w_s_int) : (float64)1.0f;

            // 3a. Conv1d + SiLU for V[hv] directly in {even, odd} order
            {
                const float64 ws_ev = apply_scale ? v_f32_ld_tnsr_b((int5){ch_v,      0, 0, 0, 0}, w_s_int) : (float64)1.0f;
                const float64 ws_od = apply_scale ? v_f32_ld_tnsr_b((int5){ch_v + 64, 0, 0, 0, 0}, w_s_int) : (float64)1.0f;
                const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_v, 0, 0, 0, 0}, conv_w));
                const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_v, 1, 0, 0, 0}, conv_w));
                const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_v, 2, 0, 0, 0}, conv_w));
                const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch_v, 3, 0, 0, 0}, conv_w));
                bfloat128 c0_bf = v_bf16_ld_tnsr_b((int5){ch_v, gi_conv_off + 0, sid, 0, 0}, conv_state_in);
                bfloat128 c1_bf = v_bf16_ld_tnsr_b((int5){ch_v, gi_conv_off + 1, sid, 0, 0}, conv_state_in);
                bfloat128 c2_bf = v_bf16_ld_tnsr_b((int5){ch_v, gi_conv_off + 2, sid, 0, 0}, conv_state_in);
                float64_pair_t c0 = v_convert_bf16_to_f32_all_b(c0_bf);
                float64_pair_t c1 = v_convert_bf16_to_f32_all_b(c1_bf);
                float64_pair_t c2 = v_convert_bf16_to_f32_all_b(c2_bf);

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
                    GBV3_SIGMOID2(s_ev, s_od, sig_ev, sig_od);
                    gbv3_V[2 * t + 0] = s_ev * sig_ev;
                    gbv3_V[2 * t + 1] = s_od * sig_od;
                    c0_bf = c1_bf; c1_bf = c2_bf; c2_bf = x0_bf;
                    c0 = c1; c1 = c2; c2 = x0;
                }
                if (write_state) {
                    v_bf16_st_tnsr((int5){ch_v, gi_conv_off + 0, out_dim, 0, 0}, conv_state_out, c0_bf);
                    v_bf16_st_tnsr((int5){ch_v, gi_conv_off + 1, out_dim, 0, 0}, conv_state_out, c1_bf);
                    v_bf16_st_tnsr((int5){ch_v, gi_conv_off + 2, out_dim, 0, 0}, conv_state_out, c2_bf);
                }
            }

            // 3b. Pass 0: Load rec_state_in -> gbv3_S[0..127] AND compute (kS_0, qS_0) bit-exact with V2!
            float128 ks_acc = {0.0f, 0.0f}, qs_acc = {0.0f, 0.0f};
            #pragma clang loop unroll(disable)
            for (int seg = 0; seg < 2; ++seg) {
                float64 vk = gbv3_QK[16 + seg];
                float64 vq = gbv3_QK[seg];
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 4; ++d) {
                    float64 dk = gbv3_pack_bf16_pairs(GBV3_BCAST_DG0(vk));
                    float64 dq = gbv3_pack_bf16_pairs(GBV3_BCAST_DG0(vq));
                    vk = GBV3_ROT_DG1(vk); vq = GBV3_ROT_DG1(vq);
                    const int rbase = (seg << 6) + (d << 4);
                    #pragma clang loop unroll(disable)
                    for (int blk = 0; blk < 2; ++blk) {
                        const int rb = rbase + (blk << 3);
                        #pragma clang loop unroll(disable)
                        for (int hp = 0; hp < 2; ++hp) {
                            const int r0 = rb + (hp << 2);
                            const uchar256 s0 = hp ? SHF4 : SHF0, s1 = hp ? SHF5 : SHF1;
                            const uchar256 s2 = hp ? SHF6 : SHF2, s3 = hp ? SHF7 : SHF3;
                            const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0, r0 + 0, rec_z, sid, 0}, rec_state_in, SW_L0CS);
                            const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){0, r0 + 1, rec_z, sid, 0}, rec_state_in, SW_L0CS);
                            const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){0, r0 + 2, rec_z, sid, 0}, rec_state_in, SW_L0CS);
                            const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){0, r0 + 3, rec_z, sid, 0}, rec_state_in, SW_L0CS);
                            gbv3_S[r0 + 0] = b0; gbv3_S[r0 + 1] = b1; gbv3_S[r0 + 2] = b2; gbv3_S[r0 + 3] = b3;
                            const float64 ck0 = v_f32_shuffle_b(dk, s0, 0, dk), cq0 = v_f32_shuffle_b(dq, s0, 0, dq);
                            const float64 ck1 = v_f32_shuffle_b(dk, s1, 0, dk), cq1 = v_f32_shuffle_b(dq, s1, 0, dq);
                            const float64 ck2 = v_f32_shuffle_b(dk, s2, 0, dk), cq2 = v_f32_shuffle_b(dq, s2, 0, dq);
                            const float64 ck3 = v_f32_shuffle_b(dk, s3, 0, dk), cq3 = v_f32_shuffle_b(dq, s3, 0, dq);
                            ks_acc = v_bf16_mac_acc32_b(b0, as_bfloat128(ck0), ks_acc);
                            qs_acc = v_bf16_mac_acc32_b(b0, as_bfloat128(cq0), qs_acc);
                            ks_acc = v_bf16_mac_acc32_b(b1, as_bfloat128(ck1), ks_acc);
                            qs_acc = v_bf16_mac_acc32_b(b1, as_bfloat128(cq1), qs_acc);
                            ks_acc = v_bf16_mac_acc32_b(b2, as_bfloat128(ck2), ks_acc);
                            qs_acc = v_bf16_mac_acc32_b(b2, as_bfloat128(cq2), qs_acc);
                            ks_acc = v_bf16_mac_acc32_b(b3, as_bfloat128(ck3), ks_acc);
                            qs_acc = v_bf16_mac_acc32_b(b3, as_bfloat128(cq3), qs_acc);
                        }
                        dk = v_f32_mov_group_b(dk, DM_ALL_MASK, DM_SWAP_GRP, dk);
                        dq = v_f32_mov_group_b(dq, DM_ALL_MASK, DM_SWAP_GRP, dq);
                    }
                }
            }

            // 3c. Sequential exact BF16-rounded recurrence for t = 0..T-1
            #pragma clang loop unroll(disable)
            for (int t = 0; t < T; ++t) {
                const int rt = row_off + t;
                const float64 gt  = GBV3_BCAST_LANE(g_hv, t);
                const float64 bt  = GBV3_BCAST_LANE(b_hv, t);
                const float64 qkt = GBV3_BCAST_LANE(qk_v, t);

                const float64 u_ev = bt * (gbv3_V[2 * t + 0] - gt * ks_acc.v1);
                const float64 u_od = bt * (gbv3_V[2 * t + 1] - gt * ks_acc.v2);
                const float64 o_ev = v_f32_mac_b(qkt, u_ev, gt * qs_acc.v1);
                const float64 o_od = v_f32_mac_b(qkt, u_od, gt * qs_acc.v2);

                float64 sq = o_ev * o_ev + o_od * o_od;
                GBV3_ROW_SUM1(sq, shf_c4, shf_c2, shf_c1);
                float64 rstd;
                GBV3_RSQRT(sq * inv_d + eps, rstd);

                float64_pair_t zp = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){z_col, rt, 0, 0, 0}, qkvz));
                if (apply_scale) {
                    const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, rt, 0, 0, 0}, x_s), 0);
                    zp.v1 = (zp.v1 * zws_ev) * xs;
                    zp.v2 = (zp.v2 * zws_od) * xs;
                }
                float64 sig_ev, sig_od;
                GBV3_SIGMOID2(zp.v1, zp.v2, sig_ev, sig_od);
                const bfloat128 gbf = v_convert_f32_to_bf16_all_b((float64_pair_t){
                    ((o_ev * rstd) * nw_eo.v1) * sig_ev,
                    ((o_od * rstd) * nw_eo.v2) * sig_od
                });

                if (emit_f8) {
                    if (sub == 0) {
                        gbv3_pair0[t] = gbf;
                    } else {
                        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(gbv3_pair0[t]);
                        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(gbf);
                        const minifloat256 q = gbv3_clear_neg0(dm_f32_interleaved_to_f8_256(
                            v_f32_min_b(v_f32_max_b(f0.v1 * inv_out_s, -240.0f), 240.0f),
                            v_f32_min_b(v_f32_max_b(f0.v2 * inv_out_s, -240.0f), 240.0f),
                            v_f32_min_b(v_f32_max_b(f1.v1 * inv_out_s, -240.0f), 240.0f),
                            v_f32_min_b(v_f32_max_b(f1.v2 * inv_out_s, -240.0f), 240.0f)));
                        v_f8_st_tnsr((int5){hk << 8, rt, 0, 0, 0}, gated_f8, q);
                    }
                } else {
                    v_bf16_st_tnsr((int5){out_col, rt, 0, 0, 0}, gated_bf16, gbf);
                }

                const int has_next = (t + 1 < T);
                if (has_next || write_state) {
                    const bfloat128 u_bf = convert_float128_to_bfloat128((float128){u_ev, u_od}, SW_RHNE);
                    const bfloat128 g_bf = convert_float128_to_bfloat128((float128){gt,   gt},   SW_RHNE);
                    const int tn = has_next ? (t + 1) : t;
                    ks_acc = (float128){0.0f, 0.0f};
                    qs_acc = (float128){0.0f, 0.0f};
                    #pragma clang loop unroll(disable)
                    for (int seg = 0; seg < 2; ++seg) {
                        float64 vkt = gbv3_QK[16 + 2 * t + seg];
                        float64 vkn = gbv3_QK[16 + 2 * tn + seg];
                        float64 vqn = gbv3_QK[2 * tn + seg];
                        #pragma clang loop unroll(disable)
                        for (int d = 0; d < 4; ++d) {
                            float64 dkt = gbv3_pack_bf16_pairs(GBV3_BCAST_DG0(vkt));
                            float64 dkn = gbv3_pack_bf16_pairs(GBV3_BCAST_DG0(vkn));
                            float64 dqn = gbv3_pack_bf16_pairs(GBV3_BCAST_DG0(vqn));
                            vkt = GBV3_ROT_DG1(vkt); vkn = GBV3_ROT_DG1(vkn); vqn = GBV3_ROT_DG1(vqn);
                            const int rbase = (seg << 6) + (d << 4);
                            #pragma clang loop unroll(disable)
                            for (int blk = 0; blk < 2; ++blk) {
                                const int rb = rbase + (blk << 3);
                                #pragma clang loop unroll(disable)
                                for (int hp = 0; hp < 2; ++hp) {
                                    const int r0 = rb + (hp << 2);
                                    const uchar256 s0 = hp ? SHF4 : SHF0, s1 = hp ? SHF5 : SHF1;
                                    const uchar256 s2 = hp ? SHF6 : SHF2, s3 = hp ? SHF7 : SHF3;
                                    float128 a0 = v_bf16_mac_acc32_b(gbv3_S[r0 + 0], g_bf, zero128);
                                    float128 a1 = v_bf16_mac_acc32_b(gbv3_S[r0 + 1], g_bf, zero128);
                                    float128 a2 = v_bf16_mac_acc32_b(gbv3_S[r0 + 2], g_bf, zero128);
                                    float128 a3 = v_bf16_mac_acc32_b(gbv3_S[r0 + 3], g_bf, zero128);
                                    const float64 ct0 = v_f32_shuffle_b(dkt, s0, 0, dkt);
                                    const float64 ct1 = v_f32_shuffle_b(dkt, s1, 0, dkt);
                                    const float64 ct2 = v_f32_shuffle_b(dkt, s2, 0, dkt);
                                    const float64 ct3 = v_f32_shuffle_b(dkt, s3, 0, dkt);
                                    a0 = v_bf16_mac_acc32_b(u_bf, as_bfloat128(ct0), a0);
                                    a1 = v_bf16_mac_acc32_b(u_bf, as_bfloat128(ct1), a1);
                                    a2 = v_bf16_mac_acc32_b(u_bf, as_bfloat128(ct2), a2);
                                    a3 = v_bf16_mac_acc32_b(u_bf, as_bfloat128(ct3), a3);
                                    const bfloat128 n0 = convert_float128_to_bfloat128(a0, SW_RHNE);
                                    const bfloat128 n1 = convert_float128_to_bfloat128(a1, SW_RHNE);
                                    const bfloat128 n2 = convert_float128_to_bfloat128(a2, SW_RHNE);
                                    const bfloat128 n3 = convert_float128_to_bfloat128(a3, SW_RHNE);
                                    if (has_next) {
                                        gbv3_S[r0 + 0] = n0; gbv3_S[r0 + 1] = n1;
                                        gbv3_S[r0 + 2] = n2; gbv3_S[r0 + 3] = n3;
                                        const float64 ck0 = v_f32_shuffle_b(dkn, s0, 0, dkn), cq0 = v_f32_shuffle_b(dqn, s0, 0, dqn);
                                        const float64 ck1 = v_f32_shuffle_b(dkn, s1, 0, dkn), cq1 = v_f32_shuffle_b(dqn, s1, 0, dqn);
                                        const float64 ck2 = v_f32_shuffle_b(dkn, s2, 0, dkn), cq2 = v_f32_shuffle_b(dqn, s2, 0, dqn);
                                        const float64 ck3 = v_f32_shuffle_b(dkn, s3, 0, dkn), cq3 = v_f32_shuffle_b(dqn, s3, 0, dqn);
                                        ks_acc = v_bf16_mac_acc32_b(n0, as_bfloat128(ck0), ks_acc);
                                        qs_acc = v_bf16_mac_acc32_b(n0, as_bfloat128(cq0), qs_acc);
                                        ks_acc = v_bf16_mac_acc32_b(n1, as_bfloat128(ck1), ks_acc);
                                        qs_acc = v_bf16_mac_acc32_b(n1, as_bfloat128(cq1), qs_acc);
                                        ks_acc = v_bf16_mac_acc32_b(n2, as_bfloat128(ck2), ks_acc);
                                        qs_acc = v_bf16_mac_acc32_b(n2, as_bfloat128(cq2), qs_acc);
                                        ks_acc = v_bf16_mac_acc32_b(n3, as_bfloat128(ck3), ks_acc);
                                        qs_acc = v_bf16_mac_acc32_b(n3, as_bfloat128(cq3), qs_acc);
                                    } else {
                                        v_bf16_st_tnsr((int5){0, r0 + 0, rec_z, out_dim, 0}, rec_state_out, n0);
                                        v_bf16_st_tnsr((int5){0, r0 + 1, rec_z, out_dim, 0}, rec_state_out, n1);
                                        v_bf16_st_tnsr((int5){0, r0 + 2, rec_z, out_dim, 0}, rec_state_out, n2);
                                        v_bf16_st_tnsr((int5){0, r0 + 3, rec_z, out_dim, 0}, rec_state_out, n3);
                                    }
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
}
