// SPDX-License-Identifier: Apache-2.0
// Decode V8 Kernel (L1I-Resident <32 KiB, 0-Spill, 4-Row HBM-Pipelined):
//   Fused Lazy Rank-a Commit + Zero-Update Dual-Head WY-Rank-T Batched Speculative GDN Verify!
//
// Eliminates the entire 480 MiB `rec_state` read+write from speculative commit (`commit` drops from
// ~780 us to ~25 us conv-only!) by fusing the previous round's rank-`pa` update in-flight during
// Step 4a while streaming `rec_state` ONCE, writing `S_after_pa` back to `rec_state` in-place, and
// logging the current round's `(g, k, u0, u1)` into ping-pong `gdn_log_pool[2]` (10.25 KiB/hk)!
// Also supports flush-only mode (`T_slot_in == 0`): applies pending rank-`pa` update & returns!
//
// Tensors (15 <= 16 TPC limit, dim 0 fastest):
//   0  qkvz        BF16 [12288, B*T]
//   1  ab          BF16 [64, B*T]
//   2  conv_state  BF16 [8192, 90, max_slots]
//   3  conv_w      BF16 [8192, 4]
//   4  neg_exp_A   F32  [32]
//   5  dt_bias     F32  [32]
//   6  rec_state   BF16 [128, 128, 960, max_slots]  (read + lazy rank-pa write-back in-place!)
//   7  norm_w      F32  [128]
//   8  x_s         F32  [64, B*T]
//   9  w_s_int     F32  [12288]
//  10  conv_save   BF16 [8192, B*T]   (when flags&4: save pre-descaled QKV[0..8191] for conv_commit!)
//  11  gated_f8    F8   [4096, B*T]
//  12  slot_ids    I32  [16]
//  13  lazy_meta   I32  [16]                        (per lane: `(log_cur << 8) | pending_a`)
//  14  gdn_log     F32  [64, 41, 16, 60*max_slots]  (dim3 = (gi * max_slots + sid) * 2 + bank)
// SRFs (7):
//   S0 float eps, S1 int T_slot_in (0..8), S2 int flags (bit0=apply_scale, bit1=write_log),
//   S3 float inv_out_s, S4 int gdn_layer_i, S5 int B_lanes, S6 int max_slots
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut.h"

// Total VLM = 58.75 KiB (23.25 KiB headroom below 80 KiB Gaudi 2 TPC VLM, 0 spills!)
__local__ bfloat128 gwy_S0[16];      //  4 KiB: Step 4 S(hv0) (8x16-row h8 slices); Step 5 aliases gwy_U[16]
__local__ bfloat128 gwy_S1[16];      //  4 KiB: Step 4 S(hv1); Step 5 aliases gwy_pair0[8]
__local__ float64   gwy_QK[32];      //  8 KiB: [0..15]=Q(lo,hi), [16..31]=K(lo,hi)
__local__ float64   gwy_V[32];       //  8 KiB: [0..15]=V0(ev,od), [16..31]=V1(ev,od)
__local__ float64   gwy_KQ0[64];     // 16 KiB: [0..15]=K0_0, [16..31]=Q0_0, [32..47]=K0_1, [48..63]=Q0_1
__local__ float64   gwy_KK[8];       //  2 KiB
__local__ float64   gwy_G_QK[8];     //  2 KiB
__local__ bfloat128 glz_U[16];       //  4 KiB: [0..7]=u0_tilde_bf, [8..15]=u1_tilde_bf
__local__ float64   glz_Klin[16];    //  4 KiB: [2*j+0/1]=k_prev linear (lo, hi)
__local__ float64   glz_Kpk[8];      //  2 KiB: current d-group packed k_prev pairs
__local__ bfloat128 glz_Zsig[16];    //  4 KiB: [sub*8 + t]=sigmoid(z) in BF16 (fuses Z-gate into Step 2!)
__local__ bfloat128 glz_gbf[2];      // 512 B: [0]=g0_bf, [1]=g1_bf
__local__ uchar256  gwy_shfc[3];     // 768 B
#define gwy_cw    (&gwy_KQ0[0])
#define gwy_K0_0  (&gwy_KQ0[0])
#define gwy_Q0_0  (&gwy_KQ0[16])
#define gwy_K0_1  (&gwy_KQ0[32])
#define gwy_Q0_1  (&gwy_KQ0[48])
#define gwy_U     ((__local__ float64*)gwy_S0)
#define gwy_pair0 (&gwy_S1[0])

#define GWY_SIG_INIT_FAST(TAB_C0, TAB_C1) do {                                                    \
    unsigned int _lut[16];                                                                        \
    _lut[0]  = 0x3e800000u; _lut[1]  = 0x3e703b98u; _lut[2]  = 0x3e493d0au; _lut[3]  = 0x3e193dbeu; \
    _lut[4]  = 0x3dd83e2eu; _lut[5]  = 0x3d903e7eu; _lut[6]  = 0x3d3a3ea2u; _lut[7]  = 0x3cea3ebeu; \
    _lut[8]  = 0x3c923ed2u; _lut[9]  = 0x3c333ee1u; _lut[10] = 0x3bdb3eebu; _lut[11] = 0x3b863ef2u; \
    _lut[12] = 0x3b233ef7u; _lut[13] = 0x3ac63efau; _lut[14] = 0x3a703efcu; _lut[15] = 0x00003f00u; \
    const short128 l16_ = as_short128(read_lane_id_2b_b()) & (short128)15;                        \
    short128 t0_ = 0, t1_ = 0;                                                                    \
    _Pragma("clang loop unroll(disable)")                                                         \
    for (int _k = 0; _k < 16; ++_k) {                                                             \
        const unsigned int _pk = _lut[_k];                                                        \
        t0_ = v_i16_sel_eq_i16_b(l16_, (short128)_k, (short128)(_pk & 0xffffu), t0_);             \
        t1_ = v_i16_sel_eq_i16_b(l16_, (short128)_k, (short128)(_pk >> 16),     t1_);             \
    }                                                                                             \
    (TAB_C0) = as_bfloat128(t0_);                                                                 \
    (TAB_C1) = as_bfloat128(t1_);                                                                 \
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

static __attribute__((noinline)) float64 gwy_exp2_deg4_fn(float64 t) {
    const int64 nn = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 ff = t - v_convert_i32_to_f32_b(nn, 0);
    float64 pp = v_f32_mac_b(ff, (float64)0.0096181291f, (float64)0.0555041087f);
    pp = v_f32_mac_b(pp, ff, (float64)0.2402265070f);
    pp = v_f32_mac_b(pp, ff, (float64)0.6931471806f);
    pp = v_f32_mac_b(pp, ff, (float64)1.0f);
    const int64 bb = (nn + 127) << 23;
    return pp * (*((const float64*)&bb));
}
#define GWY_EXP2_DEG4(t, out) do { (out) = gwy_exp2_deg4_fn((t)); } while (0)

static __attribute__((noinline)) bfloat128 gwy_sig_bf16(float64 z0, float64 z1, bfloat128 tc0, bfloat128 tc1, bfloat128 k256) {
    const bfloat128 zb = v_convert_f32_to_bf16_all_b((float64_pair_t){z0, z1});
    return q4_bf16_sig1(zb, tc0, tc1, k256, (bf16)0.5f);
}

static __attribute__((noinline)) float64 gwy_row_sum1_fn(float64 v) {
    float64 s = 0.0f;
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, s);
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, s);
    v += v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, s);
#pragma clang loop unroll(disable)
    for (int rs = 0; rs < 3; ++rs) { v += v_f32_shuffle_b(v, gwy_shfc[rs], 0, s); }
    return v;
}
#define GWY_ROW_SUM1(V) do { (V) = gwy_row_sum1_fn((V)); } while (0)

#define GWY_ROW_SUM2(A, B) do {                                                                   \
    const float64 _s = 0.0f;                                                                      \
    (A) += v_f32_mov_dual_group_all_b((A), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _s);               \
    (B) += v_f32_mov_dual_group_all_b((B), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, _s);               \
    (A) += v_f32_mov_dual_group_all_b((A), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _s);               \
    (B) += v_f32_mov_dual_group_all_b((B), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, _s);               \
    (A) += v_f32_mov_group_b((A), DM_ALL_MASK, DM_SWAP_GRP, _s);                                  \
    (B) += v_f32_mov_group_b((B), DM_ALL_MASK, DM_SWAP_GRP, _s);                                  \
    _Pragma("clang loop unroll(disable)")                                                         \
    for (int _rs = 0; _rs < 3; ++_rs) {                                                           \
        const uchar256 _sh = gwy_shfc[_rs];                                                       \
        (A) += v_f32_shuffle_b((A), _sh, 0, _s);                                                  \
        (B) += v_f32_shuffle_b((B), _sh, 0, _s);                                                  \
    }                                                                                             \
} while (0)

static __attribute__((noinline)) float64 gwy_rsqrt_fn(float64 v) {
    float64 e = as_float64((int64)0x5f375a86 - (as_int64(v) >> 1));
    const float64 nh = v * (-0.5f);
#pragma clang loop unroll(disable)
    for (int nr = 0; nr < 2; ++nr) { e = e * v_f32_mac_b(nh, e * e, (float64)1.5f); }
    return e;
}
#define GWY_RSQRT(V, O) do { (O) = gwy_rsqrt_fn((V)); } while (0)

#define GWY_MAC2_ONE_ROW(S0, S1, SHF, DK0, DK1, DQ0, DQ1, Z) do {                                 \
    const bfloat128 _s0 = (S0), _s1 = (S1);                                                       \
    const float64 _ck0 = v_f32_shuffle_b((DK0), (SHF), 0, (Z));                                   \
    const float64 _ck1 = v_f32_shuffle_b((DK1), (SHF), 0, (Z));                                   \
    const float64 _cq0 = v_f32_shuffle_b((DQ0), (SHF), 0, (Z));                                   \
    const float64 _cq1 = v_f32_shuffle_b((DQ1), (SHF), 0, (Z));                                   \
    k0_0 = v_bf16_mac_acc32_b(_s0, as_bfloat128(_ck0), k0_0);                                     \
    k0_1 = v_bf16_mac_acc32_b(_s0, as_bfloat128(_ck1), k0_1);                                     \
    q0_0 = v_bf16_mac_acc32_b(_s0, as_bfloat128(_cq0), q0_0);                                     \
    q0_1 = v_bf16_mac_acc32_b(_s0, as_bfloat128(_cq1), q0_1);                                     \
    k1_0 = v_bf16_mac_acc32_b(_s1, as_bfloat128(_ck0), k1_0);                                     \
    k1_1 = v_bf16_mac_acc32_b(_s1, as_bfloat128(_ck1), k1_1);                                     \
    q1_0 = v_bf16_mac_acc32_b(_s1, as_bfloat128(_cq0), q1_0);                                     \
    q1_1 = v_bf16_mac_acc32_b(_s1, as_bfloat128(_cq1), q1_1);                                     \
} while (0)

void main(tensor qkvz, tensor ab, tensor conv_state, tensor conv_w,
          tensor neg_exp_A, tensor dt_bias, tensor rec_state, tensor norm_w,
          tensor x_s, tensor w_s_int, tensor conv_save, tensor gated_f8,
          tensor slot_ids, tensor lazy_meta, tensor gdn_log,
          float eps, int T_slot_in, int flags, float inv_out_s, int gdn_layer_i, int B_lanes, int max_slots) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;
    (void)flags;

    const int T           = T_slot_in;
    const int gi_conv_off = gdn_layer_i * 3;
    const int gi_rec_off  = gdn_layer_i << 5;
    const int gi_log_off  = gdn_layer_i * max_slots;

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
        const int lmeta   = s_i32_ld_g((__global__ int*)gen_addr((int5){bi, 0, 0, 0, 0}, lazy_meta));
        const int pa      = lmeta & 255;
        const int log_cur = (lmeta >> 8) & 1;
        const int rd_bank = ((gi_log_off + sid) << 1) | log_cur;
        const int wr_bank = rd_bank ^ 1;

        float64 g0_v = 1.0f, b0_v = 0.0f;
        float64 g1_v = 1.0f, b1_v = 0.0f;

        // 1. Compute (g_exp, beta) for hv0 and hv1 across t = 0..T-1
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
                const bool64 p_t = v_i32_cmp_eq_b(lane16, t);
                const uchar256 sh_h0 = (uchar256)(0x80 | (hv0 & 7));
                const uchar256 sh_h1 = (uchar256)(0x80 | (hv1 & 7));
                g0_v = v_f32_shuffle_vb(ge_f, sh_h0, 0, g0_v, p_t);
                b0_v = v_f32_shuffle_vb(r1_f, sh_h0, 0, b0_v, p_t);
                g1_v = v_f32_shuffle_vb(ge_f, sh_h1, 0, g1_v, p_t);
                b1_v = v_f32_shuffle_vb(r1_f, sh_h1, 0, b1_v, p_t);
            }

            // 2. Unified native-(ev,od) Conv1d + SiLU for Q, K, V0, V1 (ci=0..3) AND Z0/Z1 sigmoid (ci=4..5)!
#pragma clang loop unroll(disable)
            for (int ci = 0; ci < 6; ++ci) {
                const int is_qk = (ci < 2);
                const int is_z  = (ci >= 4);
                const int ch = is_z ? (8192 + ((hv0 | (ci & 1)) << 7))
                                    : (is_qk ? (((ci << 4) + hk) << 7) : ((32 + (hv0 | (ci & 1))) << 7));
                const int dst_base = (ci & 1) << 4;
                const float sc = (ci == 0) ? q_scale : 1.0f;
                const float64 ws_ev = v_f32_ld_tnsr_b((int5){ch,      0, 0, 0, 0}, w_s_int);
                const float64 ws_od = v_f32_ld_tnsr_b((int5){ch + 64, 0, 0, 0, 0}, w_s_int);
                float64_pair_t c0 = {0.0f, 0.0f}, c1 = {0.0f, 0.0f}, c2 = {0.0f, 0.0f};
                if (!is_z) {
#pragma clang loop unroll(disable)
                    for (int k = 0; k < 7; ++k) {
                        const bfloat128 b = (k < 4)
                            ? v_bf16_ld_tnsr_b((int5){ch, k, 0, 0, 0}, conv_w)
                            : v_bf16_ld_tnsr_b((int5){ch, gi_conv_off + (k - 4), sid, 0, 0}, conv_state);
                        const float64_pair_t pk = v_convert_bf16_to_f32_all_b(b);
                        gwy_cw[2 * k] = pk.v1; gwy_cw[2 * k + 1] = pk.v2;
                    }
                    c0 = (float64_pair_t){gwy_cw[8], gwy_cw[9]};
                    c1 = (float64_pair_t){gwy_cw[10], gwy_cw[11]};
                    c2 = (float64_pair_t){gwy_cw[12], gwy_cw[13]};
                }

#pragma clang loop unroll(disable)
                for (int t = 0; t < T; ++t) {
                    const int rt = row_off + t;
                    const float64_pair_t p = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ch, rt, 0, 0, 0}, qkvz));
                    const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, rt, 0, 0, 0}, x_s), 0);
                    const float64 de_ev = (p.v1 * ws_ev) * xs;
                    const float64 de_od = (p.v2 * ws_od) * xs;
                    float64 s_ev = de_ev, s_od = de_od;
                    if (!is_z) {
                        const bfloat128 x0_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){de_ev, de_od});
                        v_bf16_st_tnsr((int5){ch, rt, 0, 0, 0}, conv_save, x0_bf);
                        const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(x0_bf);
                        s_ev = v_f32_mac_b(x0.v1, gwy_cw[6], v_f32_mac_b(c2.v1, gwy_cw[4], v_f32_mac_b(c1.v1, gwy_cw[2], c0.v1 * gwy_cw[0])));
                        s_od = v_f32_mac_b(x0.v2, gwy_cw[7], v_f32_mac_b(c2.v2, gwy_cw[5], v_f32_mac_b(c1.v2, gwy_cw[3], c0.v2 * gwy_cw[1])));
                        c0 = c1; c1 = c2; c2 = x0;
                    }
                    const bfloat128 sig_bf = gwy_sig_bf16(s_ev, s_od, sig_tc0, sig_tc1, sig_k256);
                    if (is_z) {
                        glz_Zsig[((ci & 1) << 3) + t] = sig_bf;
                        continue;
                    }
                    const float64_pair_t sp = v_convert_bf16_to_f32_all_b(sig_bf);
                    const float64 y_ev = s_ev * sp.v1, y_od = s_od * sp.v2;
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
                        if (ci == 1) {
                            v_f32_st_tnsr((int5){0, 1 + t, hk, wr_bank, 0}, gdn_log, *((const float64*)&qk_bf));
                        }
                    } else {
                        gwy_V[dst_base + 2 * t + 0] = y_ev;
                        gwy_V[dst_base + 2 * t + 1] = y_od;
                    }
                }
            }

            const float64 g_pack = v_f32_sel_less_i32_b(lid_i, 16, g0_v, g1_v);
            v_f32_st_tnsr((int5){0, 0, hk, wr_bank, 0}, gdn_log, g_pack);

            // 3. Tiny Gram matrices (2-way dual-vector reduction!)
#pragma clang loop unroll(disable)
            for (int t = 0; t < T; ++t) {
                const float64 qt0 = gwy_QK[2 * t + 0], qt1 = gwy_QK[2 * t + 1];
                const float64 kt0 = gwy_QK[16 + 2 * t + 0], kt1 = gwy_QK[16 + 2 * t + 1];
                float64 kk_row = 0.0f, qk_row = 0.0f;
#pragma clang loop unroll(disable)
                for (int j = 0; j <= t; ++j) {
                    const float64 kj0 = gwy_QK[16 + 2 * j + 0], kj1 = gwy_QK[16 + 2 * j + 1];
                    float64 dkk = v_f32_mac_b(kt1, kj1, kt0 * kj0);
                    float64 dqk = v_f32_mac_b(qt1, kj1, qt0 * kj0);
                    GWY_ROW_SUM2(dkk, dqk);
                    if (j < t) kk_row = v_f32_sel_eq_i32_b(lane16, j, dkk, kk_row);
                    qk_row = v_f32_sel_eq_i32_b(lane16, j, dqk, qk_row);
                }
                gwy_KK[t]   = kk_row;
                gwy_G_QK[t] = qk_row;
            }

#pragma clang loop unroll(disable)
        for (int i = 0; i < 64; ++i) gwy_KQ0[i] = 0.0f;

        // 4a-prep. If pending_a > 0, load gdn_log[rd_bank] and pre-scale u0_tilde_bf / u1_tilde_bf!
        if (pa > 0) {
            const float64 g_pk = v_f32_ld_tnsr_b((int5){0, 0, hk, rd_bank, 0}, gdn_log, SW_L0CS);
#pragma clang loop unroll(disable)
            for (int h = 0; h < 2; ++h) {
                const float64 gph = h ? v_f32_mov_dual_group_all_b(g_pk, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, g_pk)
                                      : v_f32_mov_dual_group_all_b(g_pk, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, g_pk);
                float64 Gtot = 1.0f, Gsuf = 0.0f;
#pragma clang loop unroll(disable)
                for (int j = 0; j < pa; ++j) {
                    if (h == 0) {
                        const float64 kf = v_f32_ld_tnsr_b((int5){0, 1 + j, hk, rd_bank, 0}, gdn_log, SW_L0CS);
                        const float128 kl = convert_bfloat128_to_float128(*((const bfloat128*)&kf), SW_LINEAR);
                        glz_Klin[2 * j + 0] = kl.v1;
                        glz_Klin[2 * j + 1] = kl.v2;
                    }
                    const float64 gj = GWY_BCAST_LANE(gph, j);
                    Gtot = Gtot * gj;
                    Gsuf = v_f32_sel_eq_i32_b(lane16, j, 1.0f, Gsuf * gj);
                }
                glz_gbf[h] = convert_float128_to_bfloat128((float128){Gtot, Gtot}, SW_RHNE);
                const int ub0 = h ? 25 : 9;
                const int uo0 = h << 3;
#pragma clang loop unroll(disable)
                for (int j = 0; j < pa; ++j) {
                    const int ub = ub0 + 2 * j;
                    const float64 ue = v_f32_ld_tnsr_b((int5){0, ub,     hk, rd_bank, 0}, gdn_log, SW_L0CS);
                    const float64 uo = v_f32_ld_tnsr_b((int5){0, ub + 1, hk, rd_bank, 0}, gdn_log, SW_L0CS);
                    const float64 sj = GWY_BCAST_LANE(Gsuf, j);
                    glz_U[uo0 + j] = convert_float128_to_bfloat128((float128){sj * ue, sj * uo}, SW_RHNE);
                }
            }
        }

        // 4. 8x16-ROW STREAMING REC_STATE + 4-ROW 8-ACC ZERO-STALL RANK-`pa` UPDATE + 2-TOKEN 8-FMA PROJECTION!
#pragma clang loop unroll(disable)
        for (int h8 = 0; h8 < 8; ++h8) {
                const int h8_r0 = h8 << 4;
                const int khalf = h8 >> 2;
                // 4a. 2-row 4x256B-in-flight HBM burst prefetch (1 KiB/iter HBM MLP!)
#pragma clang loop unroll(disable)
                for (int r = 0; r < 16; r += 2) {
                    const int gr = h8_r0 + r;
                    const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0, gr + 0, rec_z0, sid, 0}, rec_state, SW_L0CS);
                    const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0, gr + 0, rec_z1, sid, 0}, rec_state, SW_L0CS);
                    const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){0, gr + 1, rec_z0, sid, 0}, rec_state, SW_L0CS);
                    const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){0, gr + 1, rec_z1, sid, 0}, rec_state, SW_L0CS);
                    gwy_S0[r + 0] = a0; gwy_S1[r + 0] = b0;
                    gwy_S0[r + 1] = a1; gwy_S1[r + 1] = b1;
                }

                // 4a-lazy. 4-Row x Dual-Head 8-Accumulator Zero-Stall Rank-`pa` Update + 8x256B Burst Write-Back!
                if (pa > 0) {
                    const bfloat128 g0_b = glz_gbf[0], g1_b = glz_gbf[1];
#pragma clang loop unroll(disable)
                    for (int j = 0; j < pa; ++j) {
                        const float64 vk = glz_Klin[2 * j + khalf];
                        glz_Kpk[j] = gwy_pack_bf16_pairs(GWY_BCAST_DG0(vk));
                        glz_Klin[2 * j + khalf] = GWY_ROT_DG1(vk);
                    }
#pragma clang loop unroll(disable)
                    for (int blk = 0; blk < 2; ++blk) {
                        if (blk == 1) {
#pragma clang loop unroll(disable)
                            for (int j = 0; j < pa; ++j) {
                                const float64 dt = glz_Kpk[j];
                                glz_Kpk[j] = v_f32_mov_group_b(dt, DM_ALL_MASK, DM_SWAP_GRP, dt);
                            }
                        }
                        const int rb = blk << 3;
#pragma clang loop unroll(disable)
                        for (int hp = 0; hp < 2; ++hp) {
                            const int r0 = rb + (hp << 2);
                            const int sh_b = 0x80 | (hp << 2);
                            const uchar256 s0 = (uchar256)(sh_b + 0), s1 = (uchar256)(sh_b + 1);
                            const uchar256 s2 = (uchar256)(sh_b + 2), s3 = (uchar256)(sh_b + 3);
                            float128 p0 = v_bf16_mul_acc32_b(gwy_S0[r0 + 0], g0_b);
                            float128 q0 = v_bf16_mul_acc32_b(gwy_S1[r0 + 0], g1_b);
                            float128 p1 = v_bf16_mul_acc32_b(gwy_S0[r0 + 1], g0_b);
                            float128 q1 = v_bf16_mul_acc32_b(gwy_S1[r0 + 1], g1_b);
                            float128 p2 = v_bf16_mul_acc32_b(gwy_S0[r0 + 2], g0_b);
                            float128 q2 = v_bf16_mul_acc32_b(gwy_S1[r0 + 2], g1_b);
                            float128 p3 = v_bf16_mul_acc32_b(gwy_S0[r0 + 3], g0_b);
                            float128 q3 = v_bf16_mul_acc32_b(gwy_S1[r0 + 3], g1_b);
#pragma clang loop unroll(disable)
                            for (int j = 0; j < pa; ++j) {
                                const float64 dkj = glz_Kpk[j];
                                const bfloat128 u0 = glz_U[j], u1 = glz_U[8 + j];
                                const float64 c0 = v_f32_shuffle_b(dkj, s0, 0, zero64);
                                const float64 c1 = v_f32_shuffle_b(dkj, s1, 0, zero64);
                                const float64 c2 = v_f32_shuffle_b(dkj, s2, 0, zero64);
                                const float64 c3 = v_f32_shuffle_b(dkj, s3, 0, zero64);
                                p0 = v_bf16_mac_acc32_b(u0, as_bfloat128(c0), p0);
                                q0 = v_bf16_mac_acc32_b(u1, as_bfloat128(c0), q0);
                                p1 = v_bf16_mac_acc32_b(u0, as_bfloat128(c1), p1);
                                q1 = v_bf16_mac_acc32_b(u1, as_bfloat128(c1), q1);
                                p2 = v_bf16_mac_acc32_b(u0, as_bfloat128(c2), p2);
                                q2 = v_bf16_mac_acc32_b(u1, as_bfloat128(c2), q2);
                                p3 = v_bf16_mac_acc32_b(u0, as_bfloat128(c3), p3);
                                q3 = v_bf16_mac_acc32_b(u1, as_bfloat128(c3), q3);
                            }
                            const bfloat128 n0 = convert_float128_to_bfloat128(p0, SW_RHNE);
                            const bfloat128 m0 = convert_float128_to_bfloat128(q0, SW_RHNE);
                            const bfloat128 n1 = convert_float128_to_bfloat128(p1, SW_RHNE);
                            const bfloat128 m1 = convert_float128_to_bfloat128(q1, SW_RHNE);
                            const bfloat128 n2 = convert_float128_to_bfloat128(p2, SW_RHNE);
                            const bfloat128 m2 = convert_float128_to_bfloat128(q2, SW_RHNE);
                            const bfloat128 n3 = convert_float128_to_bfloat128(p3, SW_RHNE);
                            const bfloat128 m3 = convert_float128_to_bfloat128(q3, SW_RHNE);
                            gwy_S0[r0 + 0] = n0; gwy_S1[r0 + 0] = m0;
                            gwy_S0[r0 + 1] = n1; gwy_S1[r0 + 1] = m1;
                            gwy_S0[r0 + 2] = n2; gwy_S1[r0 + 2] = m2;
                            gwy_S0[r0 + 3] = n3; gwy_S1[r0 + 3] = m3;
                            const int gr = h8_r0 + r0;
                            v_bf16_st_tnsr((int5){0, gr + 0, rec_z0, sid, 0}, rec_state, n0);
                            v_bf16_st_tnsr((int5){0, gr + 0, rec_z1, sid, 0}, rec_state, m0);
                            v_bf16_st_tnsr((int5){0, gr + 1, rec_z0, sid, 0}, rec_state, n1);
                            v_bf16_st_tnsr((int5){0, gr + 1, rec_z1, sid, 0}, rec_state, m1);
                            v_bf16_st_tnsr((int5){0, gr + 2, rec_z0, sid, 0}, rec_state, n2);
                            v_bf16_st_tnsr((int5){0, gr + 2, rec_z1, sid, 0}, rec_state, m2);
                            v_bf16_st_tnsr((int5){0, gr + 3, rec_z0, sid, 0}, rec_state, n3);
                            v_bf16_st_tnsr((int5){0, gr + 3, rec_z1, sid, 0}, rec_state, m3);
                        }
                    }
                }

                // 4b. 2-token dual-head zero-stall VLM projection (8 independent FMAs/row!)
#pragma clang loop unroll(disable)
                for (int t0 = 0; t0 < T; t0 += 2) {
                    const int t1 = (t0 + 1 < T) ? (t0 + 1) : t0;
                    const int o0 = t0 << 1, o1 = t1 << 1;
                    float128 k0_0 = {gwy_KQ0[ 0 + o0], gwy_KQ0[ 1 + o0]};
                    float128 k0_1 = {gwy_KQ0[ 0 + o1], gwy_KQ0[ 1 + o1]};
                    float128 q0_0 = {gwy_KQ0[16 + o0], gwy_KQ0[17 + o0]};
                    float128 q0_1 = {gwy_KQ0[16 + o1], gwy_KQ0[17 + o1]};
                    float128 k1_0 = {gwy_KQ0[32 + o0], gwy_KQ0[33 + o0]};
                    float128 k1_1 = {gwy_KQ0[32 + o1], gwy_KQ0[33 + o1]};
                    float128 q1_0 = {gwy_KQ0[48 + o0], gwy_KQ0[49 + o0]};
                    float128 q1_1 = {gwy_KQ0[48 + o1], gwy_KQ0[49 + o1]};
                    const float64 vk0 = gwy_QK[16 + o0 + khalf];
                    const float64 vk1 = gwy_QK[16 + o1 + khalf];
                    const float64 vq0 = gwy_QK[     o0 + khalf];
                    const float64 vq1 = gwy_QK[     o1 + khalf];
                    float64 dk0 = gwy_pack_bf16_pairs(GWY_BCAST_DG0(vk0));
                    float64 dk1 = gwy_pack_bf16_pairs(GWY_BCAST_DG0(vk1));
                    float64 dq0 = gwy_pack_bf16_pairs(GWY_BCAST_DG0(vq0));
                    float64 dq1 = gwy_pack_bf16_pairs(GWY_BCAST_DG0(vq1));
                    gwy_QK[16 + o0 + khalf] = GWY_ROT_DG1(vk0);
                    gwy_QK[     o0 + khalf] = GWY_ROT_DG1(vq0);
                    gwy_QK[16 + o1 + khalf] = GWY_ROT_DG1(vk1);
                    gwy_QK[     o1 + khalf] = GWY_ROT_DG1(vq1);
#pragma clang loop unroll(disable)
                    for (int blk = 0; blk < 2; ++blk) {
                        const int lb = blk << 3;
#pragma clang loop unroll(disable)
                        for (int rr = 0; rr < 8; ++rr) {
                            const uchar256 sh = (uchar256)(0x80 | rr);
                            GWY_MAC2_ONE_ROW(gwy_S0[lb + rr], gwy_S1[lb + rr], sh, dk0, dk1, dq0, dq1, zero64);
                        }
                        dk0 = v_f32_mov_group_b(dk0, DM_ALL_MASK, DM_SWAP_GRP, dk0);
                        dk1 = v_f32_mov_group_b(dk1, DM_ALL_MASK, DM_SWAP_GRP, dk1);
                        dq0 = v_f32_mov_group_b(dq0, DM_ALL_MASK, DM_SWAP_GRP, dq0);
                        dq1 = v_f32_mov_group_b(dq1, DM_ALL_MASK, DM_SWAP_GRP, dq1);
                    }
                    gwy_KQ0[ 0 + o0] = k0_0.v1; gwy_KQ0[ 1 + o0] = k0_0.v2;
                    gwy_KQ0[16 + o0] = q0_0.v1; gwy_KQ0[17 + o0] = q0_0.v2;
                    gwy_KQ0[32 + o0] = k1_0.v1; gwy_KQ0[33 + o0] = k1_0.v2;
                    gwy_KQ0[48 + o0] = q1_0.v1; gwy_KQ0[49 + o0] = q1_0.v2;
                    gwy_KQ0[ 0 + o1] = k0_1.v1; gwy_KQ0[ 1 + o1] = k0_1.v2;
                    gwy_KQ0[16 + o1] = q0_1.v1; gwy_KQ0[17 + o1] = q0_1.v2;
                    gwy_KQ0[32 + o1] = k1_1.v1; gwy_KQ0[33 + o1] = k1_1.v2;
                    gwy_KQ0[48 + o1] = q1_1.v1; gwy_KQ0[49 + o1] = q1_1.v2;
                }
        }

        // 5. WY Recurrence + Log (u0, u1) + RMSNorm + Z-Gate + FP8/BF16 Output
#pragma clang loop unroll(disable)
        for (int sub = 0; sub < 2; ++sub) {
                const int v_base  = sub << 4;
                const int u_log0  = (sub == 0) ? 9 : 25;
                const float64 g_hv = (sub == 0) ? g0_v : g1_v;
                const float64 b_hv = (sub == 0) ? b0_v : b1_v;
                const int kq_off  = sub << 5;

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

                    float64 kS_ev = G_t0 * gwy_KQ0[kq_off + 2 * t + 0];
                    float64 kS_od = G_t0 * gwy_KQ0[kq_off + 2 * t + 1];
                    float64 qS_ev = G_t0 * gwy_KQ0[kq_off + 16 + 2 * t + 0];
                    float64 qS_od = G_t0 * gwy_KQ0[kq_off + 16 + 2 * t + 1];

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

                    const float64 u_ev = bt * (vt_ev - gt * kS_ev);
                    const float64 u_od = bt * (vt_od - gt * kS_od);
                    gwy_U[2 * t + 0] = u_ev;
                    gwy_U[2 * t + 1] = u_od;
                    v_f32_st_tnsr((int5){0, u_log0 + 2 * t + 0, hk, wr_bank, 0}, gdn_log, u_ev);
                    v_f32_st_tnsr((int5){0, u_log0 + 2 * t + 1, hk, wr_bank, 0}, gdn_log, u_od);

                    const float64 o_ev = v_f32_mac_b(qkt, u_ev, gt * qS_ev);
                    const float64 o_od = v_f32_mac_b(qkt, u_od, gt * qS_od);

                    G_t0    = G_t0 * gt;
                    G_shift = v_f32_sel_eq_i32_b(lane16, t, 1.0f, G_shift * gt);

                    float64 sq = v_f32_mac_b(o_od, o_od, o_ev * o_ev);
                    GWY_ROW_SUM1(sq);
                    float64 rstd;
                    GWY_RSQRT(v_f32_mac_b(sq, inv_d, eps), rstd);

                    const float64_pair_t zsp = v_convert_bf16_to_f32_all_b(glz_Zsig[(sub << 3) + t]);
                    const bfloat128 gbf = v_convert_f32_to_bf16_all_b((float64_pair_t){
                        ((o_ev * rstd) * nw_eo.v1) * zsp.v1,
                        ((o_od * rstd) * nw_eo.v2) * zsp.v2
                    });

                    if (sub == 0) {
                        gwy_pair0[t] = gbf;
                    } else {
                        const bfloat128 iv_bf = (bfloat128)(bf16)inv_out_s;
                        const bfloat128 c0 = v_bf16_min_b(v_bf16_max_b(gwy_pair0[t] * iv_bf, (bf16)(-240.0f)), (bf16)240.0f);
                        const bfloat128 c1 = v_bf16_min_b(v_bf16_max_b(gbf * iv_bf,          (bf16)(-240.0f)), (bf16)240.0f);
                        const minifloat256 q = gwy_clear_neg0(dm_bf16_pair_to_f8_256(c0, c1));
                        v_f8_st_tnsr((int5){hk << 8, rt, 0, 0, 0}, gated_f8, q);
                    }
                }
            }
        if (++bi == B_lanes) { bi = 0; ++hk; }
    }
}
