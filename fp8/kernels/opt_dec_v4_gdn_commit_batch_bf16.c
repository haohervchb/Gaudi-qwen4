// SPDX-License-Identifier: Apache-2.0
// Decode V4 Kernel: Interleaved Dual-Head 24-TPC Batched Multi-Slot GDN Speculative Commit!
//
// Upgrades over `opt_dec_v3_gdn_commit_batch_bf16.c` (100.000000% BIT-EXACT!):
//   1. Fuses `hv0 = 2*hk` and `hv1 = 2*hk + 1` into a single interleaved dual-head loop (`S0[128] + S1[128]` = 64 KiB
//      + `K[16] + V0[16] + V1[16]` = 12 KiB = 76 KiB <= 80 KiB VLM!):
//      - Computes `dkt, dkn, ct0..3, ck0..3` ONCE instead of TWICE per shared K-head `hk`!
//      - Interleaves `ks0` and `ks1` MACs (preserving exact sequential row order per head -> 100% bit-exact!)
//        halving VPU 4-cycle RAW dependency stalls!
//   2. Full-accept fast path (`T >= T_verified`): pipelines 8 rows across `hv0` + `hv1` in flight simultaneously
//      to saturate HBM read+write memory-level parallelism!
//
// Tensors (13, identical to `opt_dec_v3_gdn_commit_batch_bf16.c`):
//   0  qkvz        BF16 [12288, T_total]
//   1  ab          BF16 [64, T_total]
//   2  conv_state  BF16 [8192, 90, max_slots]
//   3  tmp_conv    BF16 [8192, 90, B]
//   4  conv_w      BF16 [8192, 4]
//   5  neg_exp_A   F32  [32]
//   6  dt_bias     F32  [32]
//   7  rec_state   BF16 [128, 128, 960, max_slots]
//   8  tmp_rec     BF16 [128, 128, 960, B]
//   9  x_s         F32  [64, T_total]
//   10 w_s_int     F32  [12288]
//   11 slot_ids    I32  [16]
//   12 acc_counts  I32  [16]
// SRFs (5): T_verified, apply_scale, gdn_layer_i, rot_off, B_lanes.
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 gcv4_S0[128];  // 32 KiB VLM (hv0)
__local__ bfloat128 gcv4_S1[128];  // 32 KiB VLM (hv1)
__local__ float64   gcv4_K[16];    //  4 KiB VLM (shared hk)
__local__ float64   gcv4_V0[16];   //  4 KiB VLM (hv0)
__local__ float64   gcv4_V1[16];   //  4 KiB VLM (hv1)

#define GCV4_BCAST_LANE(dg, j) v_f32_shuffle_b((dg), (uchar256)(0x80 | (j)), 0, (dg))
#define GCV4_BCAST_DG0(v)      v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, (v))
#define GCV4_ROT_DG1(v)        v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, (v))

static inline float64 gcv4_pack_bf16_pairs(float64 d) {
    const bfloat128 b = convert_float128_to_bfloat128((float128){d, d}, SW_RHNE);
    return *((const float64*)&b);
}

#define GCV4_EXP2_DEG4(t, out) do {                                                               \
    const float64 _tt = (t);                                                                      \
    const int64 _nn = v_convert_f32_to_i32_b(_tt, SW_RHNE);                                       \
    const float64 _ff = _tt - v_convert_i32_to_f32_b(_nn, 0);                                     \
    const float64 _pp = (((0.0096181291f * _ff + 0.0555041087f) * _ff + 0.2402265070f) * _ff + 0.6931471806f) * _ff + 1.0f; \
    const int64 _bb = (_nn + 127) << 23;                                                          \
    (out) = _pp * (*((const float64*)&_bb));                                                      \
} while (0)

#define GCV4_SIGMOID2(z0, z1, o0, o1) do {                                                        \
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

#define GCV4_ROW_SUM1(V, C4, C2, C1) do {                                                         \
    float64 _s = 0.0f;                                                                            \
    (V) += v_f32_mov_dual_group_all_b((V), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _s);               \
    (V) += v_f32_mov_dual_group_all_b((V), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _s);               \
    (V) += v_f32_mov_group_b((V), DM_ALL_MASK, DM_SWAP_GRP, _s);                                  \
    _s = v_f32_shuffle_b((V), (C4), 0, _s); (V) += _s;                                            \
    _s = v_f32_shuffle_b((V), (C2), 0, _s); (V) += _s;                                            \
    _s = v_f32_shuffle_b((V), (C1), 0, _s); (V) += _s;                                            \
} while (0)

#define GCV4_RSQRT(V, O) do {                                                                     \
    const float64 _v = (V);                                                                       \
    float64 _e = as_float64((int64)0x5f375a86 - (as_int64(_v) >> 1));                             \
    const float64 _h = _v * 0.5f;                                                                 \
    _e = _e * (1.5f - _h * (_e * _e));                                                            \
    (O) = _e * (1.5f - _h * (_e * _e));                                                           \
} while (0)

void main(tensor qkvz, tensor ab, tensor conv_state, tensor tmp_conv,
          tensor conv_w, tensor neg_exp_A, tensor dt_bias,
          tensor rec_state, tensor tmp_rec,
          tensor x_s, tensor w_s_int, tensor slot_ids, tensor acc_counts,
          int T_verified, int apply_scale_in, int gdn_layer_i, int rot_off, int B_lanes) {
    cache_invalidate(SW_D);
    const int apply_scale  = apply_scale_in & 1;
    const int force_replay = (apply_scale_in >> 1) & 1;
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int gi_conv_off = gdn_layer_i * 3;
    const int gi_rec_off  = gdn_layer_i << 5;
    const int total_items = B_lanes << 4;

    const uint64 lid    = read_lane_id_4b_b();
    const int64  lane16 = ((int64)lid) & 15;
    const uint64 l8     = lid & 7u;
    const uint64 c4_u   = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u   = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u   = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 shf_c4 = *((const uchar256*)&c4_u);
    const uchar256 shf_c2 = *((const uchar256*)&c2_u);
    const uchar256 shf_c1 = *((const uchar256*)&c1_u);

    const float64 neg_a = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, neg_exp_A);
    const float64 dt_b  = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, dt_bias);
    const float128 zero128 = {0.0f, 0.0f};

    const uchar256 SHF0 = (uchar256)0x80, SHF1 = (uchar256)0x81, SHF2 = (uchar256)0x82, SHF3 = (uchar256)0x83;
    const uchar256 SHF4 = (uchar256)0x84, SHF5 = (uchar256)0x85, SHF6 = (uchar256)0x86, SHF7 = (uchar256)0x87;

    #pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        int idx = item + rot_off;
        if (B_lanes == 1) {
            if (idx >= 24) idx -= 24;
            if (idx >= 16) continue;
        } else {
            if (idx >= total_items) idx -= total_items;
        }
        const int hk      = idx / B_lanes;
        const int bi      = idx - hk * B_lanes;
        const int hv0     = hk << 1;
        const int hv1     = hv0 | 1;
        const int rec_z0  = gi_rec_off + hv0;
        const int rec_z1  = gi_rec_off + hv1;
        const int row_off = bi * T_verified;
        const int sid     = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, slot_ids));
        const int T       = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, acc_counts));

        // Fast Path: 100% Full Acceptance -> 8-row pipelined dual-head HBM burst copy!
        if (!force_replay && T >= T_verified) {
            const int chs[4] = {hk << 7, (16 + hk) << 7, (32 + hv0) << 7, (32 + hv1) << 7};
            #pragma clang loop unroll(disable)
            for (int c = 0; c < 4; ++c) {
                const int ch = chs[c];
                const bfloat128 s0 = v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + 0, bi, 0, 0}, tmp_conv);
                const bfloat128 s1 = v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + 1, bi, 0, 0}, tmp_conv);
                const bfloat128 s2 = v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + 2, bi, 0, 0}, tmp_conv);
                v_bf16_st_tnsr((int5){ch, gi_conv_off + 0, sid, 0, 0}, conv_state, s0);
                v_bf16_st_tnsr((int5){ch, gi_conv_off + 1, sid, 0, 0}, conv_state, s1);
                v_bf16_st_tnsr((int5){ch, gi_conv_off + 2, sid, 0, 0}, conv_state, s2);
            }
            #pragma clang loop unroll(disable)
            for (int r = 0; r < 128; r += 4) {
                const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0, r + 0, rec_z0, bi, 0}, tmp_rec, SW_L0CS);
                const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){0, r + 1, rec_z0, bi, 0}, tmp_rec, SW_L0CS);
                const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){0, r + 2, rec_z0, bi, 0}, tmp_rec, SW_L0CS);
                const bfloat128 a3 = v_bf16_ld_tnsr_b((int5){0, r + 3, rec_z0, bi, 0}, tmp_rec, SW_L0CS);
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0, r + 0, rec_z1, bi, 0}, tmp_rec, SW_L0CS);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){0, r + 1, rec_z1, bi, 0}, tmp_rec, SW_L0CS);
                const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){0, r + 2, rec_z1, bi, 0}, tmp_rec, SW_L0CS);
                const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){0, r + 3, rec_z1, bi, 0}, tmp_rec, SW_L0CS);
                v_bf16_st_tnsr((int5){0, r + 0, rec_z0, sid, 0}, rec_state, a0);
                v_bf16_st_tnsr((int5){0, r + 1, rec_z0, sid, 0}, rec_state, a1);
                v_bf16_st_tnsr((int5){0, r + 2, rec_z0, sid, 0}, rec_state, a2);
                v_bf16_st_tnsr((int5){0, r + 3, rec_z0, sid, 0}, rec_state, a3);
                v_bf16_st_tnsr((int5){0, r + 0, rec_z1, sid, 0}, rec_state, b0);
                v_bf16_st_tnsr((int5){0, r + 1, rec_z1, sid, 0}, rec_state, b1);
                v_bf16_st_tnsr((int5){0, r + 2, rec_z1, sid, 0}, rec_state, b2);
                v_bf16_st_tnsr((int5){0, r + 3, rec_z1, sid, 0}, rec_state, b3);
            }
            continue;
        }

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

        // 2. Compute (g_exp, beta) for hv0 & hv1 across t = 0..T-1
        float64 g0_v = 1.0f, b0_v = 0.0f, g1_v = 1.0f, b1_v = 0.0f;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < T; ++t) {
            const float64 ab_lin = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){0, row_off + t, 0, 0, 0}, ab), SW_LINEAR).v1;
            const float64 b_v = v_f32_mov_dual_group_all_b(ab_lin, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, ab_lin);
            const float64 x_sp = ab_lin + dt_b;
            const float64 ax = v_f32_min_b(v_f32_abs_b(x_sp), 87.0f);
            const float64 bc = v_f32_min_b(v_f32_max_b(b_v, -87.0f), 87.0f);
            float64 u_sp, e_b;
            GCV4_EXP2_DEG4(ax * (-1.4426950408889634f), u_sp);
            GCV4_EXP2_DEG4(bc * (-1.4426950408889634f), e_b);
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
            GCV4_EXP2_DEG4(g_c * 1.4426950408889634f, g_exp);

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

        // 3. Conv1d + SiLU + L2-Norm for K[hk]
        {
            const int ch_k = (16 + hk) << 7;
            const float64 ws_ev = apply_scale ? v_f32_ld_tnsr_b((int5){ch_k,      0, 0, 0, 0}, w_s_int) : (float64)1.0f;
            const float64 ws_od = apply_scale ? v_f32_ld_tnsr_b((int5){ch_k + 64, 0, 0, 0, 0}, w_s_int) : (float64)1.0f;
            const float128 w0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){ch_k, 0, 0, 0, 0}, conv_w), SW_LINEAR);
            const float128 w1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){ch_k, 1, 0, 0, 0}, conv_w), SW_LINEAR);
            const float128 w2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){ch_k, 2, 0, 0, 0}, conv_w), SW_LINEAR);
            const float128 w3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){ch_k, 3, 0, 0, 0}, conv_w), SW_LINEAR);
            bfloat128 c0_bf = v_bf16_ld_tnsr_b((int5){ch_k, gi_conv_off + 0, sid, 0, 0}, conv_state);
            bfloat128 c1_bf = v_bf16_ld_tnsr_b((int5){ch_k, gi_conv_off + 1, sid, 0, 0}, conv_state);
            bfloat128 c2_bf = v_bf16_ld_tnsr_b((int5){ch_k, gi_conv_off + 2, sid, 0, 0}, conv_state);
            float128 c0 = convert_bfloat128_to_float128(c0_bf, SW_LINEAR);
            float128 c1 = convert_bfloat128_to_float128(c1_bf, SW_LINEAR);
            float128 c2 = convert_bfloat128_to_float128(c2_bf, SW_LINEAR);

            #pragma clang loop unroll(disable)
            for (int t = 0; t < T; ++t) {
                const int rt = row_off + t;
                bfloat128 x0_bf = v_bf16_ld_tnsr_b((int5){ch_k, rt, 0, 0, 0}, qkvz);
                if (apply_scale) {
                    const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, rt, 0, 0, 0}, x_s), 0);
                    const float64_pair_t p = v_convert_bf16_to_f32_all_b(x0_bf);
                    x0_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){(p.v1 * ws_ev) * xs, (p.v2 * ws_od) * xs});
                }
                const float128 x0 = convert_bfloat128_to_float128(x0_bf, SW_LINEAR);
                const float64 s_lo = v_f32_mac_b(x0.v1, w3.v1, v_f32_mac_b(c2.v1, w2.v1, v_f32_mac_b(c1.v1, w1.v1, c0.v1 * w0.v1)));
                const float64 s_hi = v_f32_mac_b(x0.v2, w3.v2, v_f32_mac_b(c2.v2, w2.v2, v_f32_mac_b(c1.v2, w1.v2, c0.v2 * w0.v2)));
                float64 sig_lo, sig_hi;
                GCV4_SIGMOID2(s_lo, s_hi, sig_lo, sig_hi);
                const float64 y_lo = s_lo * sig_lo, y_hi = s_hi * sig_hi;
                float64 ss = y_lo * y_lo + y_hi * y_hi;
                GCV4_ROW_SUM1(ss, shf_c4, shf_c2, shf_c1);
                float64 e;
                GCV4_RSQRT(ss + 1.0e-6f, e);
                gcv4_K[2 * t + 0] = y_lo * e;
                gcv4_K[2 * t + 1] = y_hi * e;
                c0_bf = c1_bf; c1_bf = c2_bf; c2_bf = x0_bf;
                c0 = c1; c1 = c2; c2 = x0;
            }
            v_bf16_st_tnsr((int5){ch_k, gi_conv_off + 0, sid, 0, 0}, conv_state, c0_bf);
            v_bf16_st_tnsr((int5){ch_k, gi_conv_off + 1, sid, 0, 0}, conv_state, c1_bf);
            v_bf16_st_tnsr((int5){ch_k, gi_conv_off + 2, sid, 0, 0}, conv_state, c2_bf);
        }

        // 4a. Conv1d + SiLU for V[hv0] and V[hv1] -> gcv4_V0 / gcv4_V1
        #pragma clang loop unroll(disable)
        for (int sub = 0; sub < 2; ++sub) {
            const int ch_v = (32 + (hv0 | sub)) << 7;
            __local__ float64* v_dst = (sub == 0) ? gcv4_V0 : gcv4_V1;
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
                GCV4_SIGMOID2(s_ev, s_od, sig_ev, sig_od);
                v_dst[2 * t + 0] = s_ev * sig_ev;
                v_dst[2 * t + 1] = s_od * sig_od;
                c0_bf = c1_bf; c1_bf = c2_bf; c2_bf = x0_bf;
                c0 = c1; c1 = c2; c2 = x0;
            }
            v_bf16_st_tnsr((int5){ch_v, gi_conv_off + 0, sid, 0, 0}, conv_state, c0_bf);
            v_bf16_st_tnsr((int5){ch_v, gi_conv_off + 1, sid, 0, 0}, conv_state, c1_bf);
            v_bf16_st_tnsr((int5){ch_v, gi_conv_off + 2, sid, 0, 0}, conv_state, c2_bf);
        }

        // 4b. Interleaved Dual-Head Pass 0: load rec_state(hv0, hv1) -> S0/S1 + bit-exact kS_0 for both heads!
        float128 ks0 = {0.0f, 0.0f}, ks1 = {0.0f, 0.0f};
        #pragma clang loop unroll(disable)
        for (int seg = 0; seg < 2; ++seg) {
            float64 vk = gcv4_K[seg];
            #pragma clang loop unroll(disable)
            for (int d = 0; d < 4; ++d) {
                float64 dk = gcv4_pack_bf16_pairs(GCV4_BCAST_DG0(vk));
                vk = GCV4_ROT_DG1(vk);
                const int rbase = (seg << 6) + (d << 4);
                #pragma clang loop unroll(disable)
                for (int blk = 0; blk < 2; ++blk) {
                    const int rb = rbase + (blk << 3);
                    #pragma clang loop unroll(disable)
                    for (int hp = 0; hp < 2; ++hp) {
                        const int r0 = rb + (hp << 2);
                        const uchar256 s0 = hp ? SHF4 : SHF0, s1 = hp ? SHF5 : SHF1;
                        const uchar256 s2 = hp ? SHF6 : SHF2, s3 = hp ? SHF7 : SHF3;
                        const float64 ck0 = v_f32_shuffle_b(dk, s0, 0, dk);
                        const float64 ck1 = v_f32_shuffle_b(dk, s1, 0, dk);
                        const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0, r0 + 0, rec_z0, sid, 0}, rec_state, SW_L0CS);
                        const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0, r0 + 0, rec_z1, sid, 0}, rec_state, SW_L0CS);
                        const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){0, r0 + 1, rec_z0, sid, 0}, rec_state, SW_L0CS);
                        const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){0, r0 + 1, rec_z1, sid, 0}, rec_state, SW_L0CS);
                        gcv4_S0[r0 + 0] = a0; gcv4_S1[r0 + 0] = b0;
                        gcv4_S0[r0 + 1] = a1; gcv4_S1[r0 + 1] = b1;
                        ks0 = v_bf16_mac_acc32_b(a0, as_bfloat128(ck0), ks0);
                        ks1 = v_bf16_mac_acc32_b(b0, as_bfloat128(ck0), ks1);
                        ks0 = v_bf16_mac_acc32_b(a1, as_bfloat128(ck1), ks0);
                        ks1 = v_bf16_mac_acc32_b(b1, as_bfloat128(ck1), ks1);

                        const float64 ck2 = v_f32_shuffle_b(dk, s2, 0, dk);
                        const float64 ck3 = v_f32_shuffle_b(dk, s3, 0, dk);
                        const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){0, r0 + 2, rec_z0, sid, 0}, rec_state, SW_L0CS);
                        const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){0, r0 + 2, rec_z1, sid, 0}, rec_state, SW_L0CS);
                        const bfloat128 a3 = v_bf16_ld_tnsr_b((int5){0, r0 + 3, rec_z0, sid, 0}, rec_state, SW_L0CS);
                        const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){0, r0 + 3, rec_z1, sid, 0}, rec_state, SW_L0CS);
                        gcv4_S0[r0 + 2] = a2; gcv4_S1[r0 + 2] = b2;
                        gcv4_S0[r0 + 3] = a3; gcv4_S1[r0 + 3] = b3;
                        ks0 = v_bf16_mac_acc32_b(a2, as_bfloat128(ck2), ks0);
                        ks1 = v_bf16_mac_acc32_b(b2, as_bfloat128(ck2), ks1);
                        ks0 = v_bf16_mac_acc32_b(a3, as_bfloat128(ck3), ks0);
                        ks1 = v_bf16_mac_acc32_b(b3, as_bfloat128(ck3), ks1);
                    }
                    dk = v_f32_mov_group_b(dk, DM_ALL_MASK, DM_SWAP_GRP, dk);
                }
            }
        }

        // 4c. Interleaved Dual-Head Sequential BF16 Updates for t = 0..T-1 (100% bit-exact!)
        #pragma clang loop unroll(disable)
        for (int t = 0; t < T; ++t) {
            const float64 gt0 = GCV4_BCAST_LANE(g0_v, t);
            const float64 bt0 = GCV4_BCAST_LANE(b0_v, t);
            const float64 gt1 = GCV4_BCAST_LANE(g1_v, t);
            const float64 bt1 = GCV4_BCAST_LANE(b1_v, t);
            const bfloat128 u0_bf = convert_float128_to_bfloat128((float128){
                bt0 * (gcv4_V0[2 * t + 0] - gt0 * ks0.v1),
                bt0 * (gcv4_V0[2 * t + 1] - gt0 * ks0.v2)}, SW_RHNE);
            const bfloat128 u1_bf = convert_float128_to_bfloat128((float128){
                bt1 * (gcv4_V1[2 * t + 0] - gt1 * ks1.v1),
                bt1 * (gcv4_V1[2 * t + 1] - gt1 * ks1.v2)}, SW_RHNE);
            const bfloat128 g0_bf = convert_float128_to_bfloat128((float128){gt0, gt0}, SW_RHNE);
            const bfloat128 g1_bf = convert_float128_to_bfloat128((float128){gt1, gt1}, SW_RHNE);
            const int has_next = (t + 1 < T);
            const int tn = has_next ? (t + 1) : t;
            ks0 = (float128){0.0f, 0.0f};
            ks1 = (float128){0.0f, 0.0f};

            #pragma clang loop unroll(disable)
            for (int seg = 0; seg < 2; ++seg) {
                float64 vkt = gcv4_K[2 * t + seg];
                float64 vkn = gcv4_K[2 * tn + seg];
                #pragma clang loop unroll(disable)
                for (int d = 0; d < 4; ++d) {
                    float64 dkt = gcv4_pack_bf16_pairs(GCV4_BCAST_DG0(vkt));
                    float64 dkn = has_next ? gcv4_pack_bf16_pairs(GCV4_BCAST_DG0(vkn)) : dkt;
                    vkt = GCV4_ROT_DG1(vkt);
                    if (has_next) vkn = GCV4_ROT_DG1(vkn);
                    const int rbase = (seg << 6) + (d << 4);
                    #pragma clang loop unroll(disable)
                    for (int blk = 0; blk < 2; ++blk) {
                        const int rb = rbase + (blk << 3);
                        #pragma clang loop unroll(disable)
                        for (int hp = 0; hp < 2; ++hp) {
                            const int r0 = rb + (hp << 2);
                            const uchar256 s0 = hp ? SHF4 : SHF0, s1 = hp ? SHF5 : SHF1;
                            const uchar256 s2 = hp ? SHF6 : SHF2, s3 = hp ? SHF7 : SHF3;

                            // Rows r0+0, r0+1 (interleaved hv0 & hv1)
                            const float64 ct0 = v_f32_shuffle_b(dkt, s0, 0, dkt);
                            const float64 ct1 = v_f32_shuffle_b(dkt, s1, 0, dkt);
                            float128 p0 = v_bf16_mac_acc32_b(gcv4_S0[r0 + 0], g0_bf, zero128);
                            float128 q0 = v_bf16_mac_acc32_b(gcv4_S1[r0 + 0], g1_bf, zero128);
                            float128 p1 = v_bf16_mac_acc32_b(gcv4_S0[r0 + 1], g0_bf, zero128);
                            float128 q1 = v_bf16_mac_acc32_b(gcv4_S1[r0 + 1], g1_bf, zero128);
                            p0 = v_bf16_mac_acc32_b(u0_bf, as_bfloat128(ct0), p0);
                            q0 = v_bf16_mac_acc32_b(u1_bf, as_bfloat128(ct0), q0);
                            p1 = v_bf16_mac_acc32_b(u0_bf, as_bfloat128(ct1), p1);
                            q1 = v_bf16_mac_acc32_b(u1_bf, as_bfloat128(ct1), q1);
                            const bfloat128 na0 = convert_float128_to_bfloat128(p0, SW_RHNE);
                            const bfloat128 nb0 = convert_float128_to_bfloat128(q0, SW_RHNE);
                            const bfloat128 na1 = convert_float128_to_bfloat128(p1, SW_RHNE);
                            const bfloat128 nb1 = convert_float128_to_bfloat128(q1, SW_RHNE);
                            if (has_next) {
                                gcv4_S0[r0 + 0] = na0; gcv4_S1[r0 + 0] = nb0;
                                gcv4_S0[r0 + 1] = na1; gcv4_S1[r0 + 1] = nb1;
                                const float64 ck0 = v_f32_shuffle_b(dkn, s0, 0, dkn);
                                const float64 ck1 = v_f32_shuffle_b(dkn, s1, 0, dkn);
                                ks0 = v_bf16_mac_acc32_b(na0, as_bfloat128(ck0), ks0);
                                ks1 = v_bf16_mac_acc32_b(nb0, as_bfloat128(ck0), ks1);
                                ks0 = v_bf16_mac_acc32_b(na1, as_bfloat128(ck1), ks0);
                                ks1 = v_bf16_mac_acc32_b(nb1, as_bfloat128(ck1), ks1);
                            } else {
                                v_bf16_st_tnsr((int5){0, r0 + 0, rec_z0, sid, 0}, rec_state, na0);
                                v_bf16_st_tnsr((int5){0, r0 + 0, rec_z1, sid, 0}, rec_state, nb0);
                                v_bf16_st_tnsr((int5){0, r0 + 1, rec_z0, sid, 0}, rec_state, na1);
                                v_bf16_st_tnsr((int5){0, r0 + 1, rec_z1, sid, 0}, rec_state, nb1);
                            }

                            // Rows r0+2, r0+3 (interleaved hv0 & hv1)
                            const float64 ct2 = v_f32_shuffle_b(dkt, s2, 0, dkt);
                            const float64 ct3 = v_f32_shuffle_b(dkt, s3, 0, dkt);
                            float128 p2 = v_bf16_mac_acc32_b(gcv4_S0[r0 + 2], g0_bf, zero128);
                            float128 q2 = v_bf16_mac_acc32_b(gcv4_S1[r0 + 2], g1_bf, zero128);
                            float128 p3 = v_bf16_mac_acc32_b(gcv4_S0[r0 + 3], g0_bf, zero128);
                            float128 q3 = v_bf16_mac_acc32_b(gcv4_S1[r0 + 3], g1_bf, zero128);
                            p2 = v_bf16_mac_acc32_b(u0_bf, as_bfloat128(ct2), p2);
                            q2 = v_bf16_mac_acc32_b(u1_bf, as_bfloat128(ct2), q2);
                            p3 = v_bf16_mac_acc32_b(u0_bf, as_bfloat128(ct3), p3);
                            q3 = v_bf16_mac_acc32_b(u1_bf, as_bfloat128(ct3), q3);
                            const bfloat128 na2 = convert_float128_to_bfloat128(p2, SW_RHNE);
                            const bfloat128 nb2 = convert_float128_to_bfloat128(q2, SW_RHNE);
                            const bfloat128 na3 = convert_float128_to_bfloat128(p3, SW_RHNE);
                            const bfloat128 nb3 = convert_float128_to_bfloat128(q3, SW_RHNE);
                            if (has_next) {
                                gcv4_S0[r0 + 2] = na2; gcv4_S1[r0 + 2] = nb2;
                                gcv4_S0[r0 + 3] = na3; gcv4_S1[r0 + 3] = nb3;
                                const float64 ck2 = v_f32_shuffle_b(dkn, s2, 0, dkn);
                                const float64 ck3 = v_f32_shuffle_b(dkn, s3, 0, dkn);
                                ks0 = v_bf16_mac_acc32_b(na2, as_bfloat128(ck2), ks0);
                                ks1 = v_bf16_mac_acc32_b(nb2, as_bfloat128(ck2), ks1);
                                ks0 = v_bf16_mac_acc32_b(na3, as_bfloat128(ck3), ks0);
                                ks1 = v_bf16_mac_acc32_b(nb3, as_bfloat128(ck3), ks1);
                            } else {
                                v_bf16_st_tnsr((int5){0, r0 + 2, rec_z0, sid, 0}, rec_state, na2);
                                v_bf16_st_tnsr((int5){0, r0 + 2, rec_z1, sid, 0}, rec_state, nb2);
                                v_bf16_st_tnsr((int5){0, r0 + 3, rec_z0, sid, 0}, rec_state, na3);
                                v_bf16_st_tnsr((int5){0, r0 + 3, rec_z1, sid, 0}, rec_state, nb3);
                            }
                        }
                        dkt = v_f32_mov_group_b(dkt, DM_ALL_MASK, DM_SWAP_GRP, dkt);
                        if (has_next) dkn = v_f32_mov_group_b(dkn, DM_ALL_MASK, DM_SWAP_GRP, dkn);
                    }
                }
            }
        }
    }
}
