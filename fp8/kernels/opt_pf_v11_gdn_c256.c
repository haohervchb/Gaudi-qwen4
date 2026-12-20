// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernels:
//   Qwen4-35B-A3B (BF16) Warroom GDN Prefill v3.5 TURBO (Chunkwise-256, 100% On-Chip SRAM @ R=512 N=2!)
//
// 5 Specialized Standalone ELFs (compiled into kernels/build_warroom_gdn/):
//   - Mode 4 (`0x10`): `qwen4_gdn_pf_v3_ab_gcum.o`
//       C=256 exact deg-5 sigmoid+softplus+prefix_sum + midpoint-factored rank-1 decay scalars
//       (`gcum, beta, bexp, eg, edec, upos, uneg, nb_upos` -> F32 [256,32,N,8] + `meta` [64,32,N]).
//       SW_L0CS HBM streaming + 4-row BF16 unroll.
//   - Mode 0 (`0x01`): `qwen4_gdn_pf_v3_conv_l2.o`
//       64-token sub-chunked 1-op `v_bf16_mac_acc32_b` Conv1d (`SW_L0CS`) + 8-Op VRF-Shuffle BF16 SiLU
//       (`qwen4_bf16_lut.h`, 2.2x faster!) + Exact FP32 L2 Norm + Pre-converted BF16 rrms + `q4_undef_bf16()`
//       zero-vmov FUSED `q_exp` & `k_dec` emission.
//   - Mode 1 (`0x02`): `qwen4_gdn_pf_v3_tril32.o`
//       C=256 rank-1 zero-`exp()` + 3-TIER ZERO-REGRESSION REAL-WEIGHT FAST-DECAY ENGINE:
//         Tier 1: `d_max < -20.0f` (`exp(-20) = 2e-9`) -> instant 1-cycle zero-fill!
//         Tier 2: local tile span `<= 80.0f` -> local midpoint rank-1 zero-`exp()` (exact same fast BF16 loop!)
//         Tier 3: monotonic row-skip + exact FP32 diff + 10-op 128-lane BF16 Deg-3 `exp` (10x faster than FP32!)
//       Eliminates the `+6.12 us/tok` real-weight fast-decay straggler penalty completely!
//   - Mode 2 (`0x04`): `qwen4_gdn_pf_v3_pack_prep.o`
//       sub=0 (`pack128`, 8-row unroll + optional `flags[6:5]` half-split for MME overlap!)
//       sub=1 (`pack256`, 8-row unroll)
//       sub=2 (`prep_qkd_ch`, 3-Tier Fast-Decay Engine + diagonal-only fast path + zero-vmov BF16!)
//       sub=3 (`pack64`, 8-row unroll + optional `flags[6:5]` half-split for MME overlap!)
//   - Mode 3 (`0x08`): `qwen4_gdn_pf_v3_comb.o`
//       sub=0 (`v_new_bf16`, 8-row unroll)
//       sub=1 (`S_update`, branch-hoisted specialized loops -> 2x faster!)
//       sub=2 (`out_norm_batched`, 3-pass 32-token VLM + 4x interleaved `float128 x2` RSQRT [0 NOPs!] +
//              8-Op VRF-Shuffle BF16 Sigmoid + `SW_L0CS` -> ~2.4x faster!)
//       sub=3 (`cast_S_bf16`)
//
// LUT-free, small_vlm = 0, 80 KiB Large-VLM, ALL `.text < 32 KiB`, `-Wall -Werror`.
#pragma clang fp contract(off)

#include "direct_math.h"
#include "qwen4_bf16_lut.h"

#ifndef Q4_GDNV3_MODE_MASK
#define Q4_GDNV3_MODE_MASK 0x1f
#endif
#ifndef Q4_GDNV3_C128
#define Q4_GDNV3_C128 0
#endif

static inline __attribute__((unused)) float64 q4_undef_f32(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    float64 u;
    return u;
#pragma clang diagnostic pop
}

#if (Q4_GDNV3_MODE_MASK & 0x01)
__local__ bfloat128 v3_bw_vlm[8];    // 2 KiB: [0..3]=bw0..bw3, [4..6]=bf0..bf2, [7]=ws_bf
__local__ bfloat128 v3_xs_vlm[1];    // 0.25 KiB: 64-tok packed per-token FP8 activation scale xs_bf
__local__ float64   v3_bias_vlm[2];  // 0.5 KiB: even/odd FP32 bias for v_bf16_mac_acc32_b
__local__ bfloat128 v3_bf_vlm[32];   // 8 KiB: 32 tokens of Conv1d / SiLU BF16
__local__ float64   v3_sq_vlm[32];   // 8 KiB: 32 tokens x 1 FP32 partial sum-of-squares
__local__ bfloat128 v3_rk_vlm[4];    // 1 KiB: 4 x bfloat128 pre-converted L2 rsqrt scales (8 toks/vec!)
#endif
#if (Q4_GDNV3_MODE_MASK & 0x02)
__local__ float64   v3_rows64[64];    // 16 KiB: 64x64 FP32 block B (reused for T_16!)
__local__ float64   v3_diag16[16];    //  4 KiB: packed [D00, D11, D22, D33]
__local__ float64   v3_tmp16[16];     //  4 KiB: [D00, D00, D22, D22] (total 24 KiB <= 80 KiB!)
#endif
#if (Q4_GDNV3_MODE_MASK & 0x40)
__local__ float64   v3_rows64[64];    // 16 KiB: 64x64 FP32 B ([0..31] reused for T_16!)
__local__ float64   v3_diag16[16];    //  4 KiB: packed [D00, D11, D22, D33]
__local__ float64   v3_tmp16[16];     //  4 KiB: [D00, D00, D22, D22]
__local__ bfloat128 v3_d32e_bf[32];   //  8 KiB: D32_e[0..31] BF16 replicated x4 across DG0..3!
__local__ bfloat128 v3_t32_bf[32];    //  8 KiB: T32[0..31]   BF16 replicated x4 across DG0..3!
__local__ bfloat128 v3_d32o_bf4[8];   //  2 KiB: D32_o[4 rows/vec] BF16 (total 42 KiB <= 80 KiB!)
#endif
#if (Q4_GDNV3_MODE_MASK & 0x08)
__local__ bfloat128 v3_obf_vlm[32];  // 8 KiB: 32 tokens of (o * norm_w) BF16
__local__ float64   v3_osq_vlm[32];  // 8 KiB: 32 tokens of partial sum-of-squares FP32
__local__ bfloat128 v3_ork_vlm[4];   // 1 KiB: 4 x bfloat128 pre-converted RMSNorm rsqrt scales
#endif
#if (Q4_GDNV3_MODE_MASK & 0x10)
__local__ float64 v3_ab_vlm[24];      // 2 KiB: half-0 gv0, gv1, bv0, bv1
#endif

#if (Q4_GDNV3_MODE_MASK & 0x4f)
#define V3_GRP_BCAST0 (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define V3_GRP_BCAST1 (SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#endif

#if (Q4_GDNV3_MODE_MASK & 0x4f)
// Broadcast 16-lane BF16 group (dg01 in {0,1}, g01 in {0,1}) of a 64-element BF16 vector across all 8 groups!
static inline __attribute__((unused)) bfloat128 v3_bf16_bcast64_16(bfloat128 v, int dg01, int g01) {
    bfloat128 d = v_bf16_mov_dual_group_all_b(v, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, q4_undef_bf16(), dg01 == 0, 0);
    d = v_bf16_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, d, dg01 != 0, 0);
    bfloat128 r = v_bf16_mov_group_b(d, DM_ALL_MASK, V3_GRP_BCAST0, d, g01 == 0, 0);
    return v_bf16_mov_group_b(d, DM_ALL_MASK, V3_GRP_BCAST1, r, g01 != 0, 0);
}

// Zero-pack 8-token broadcast from `v_convert_f32_to_bf16_all_b({f64, f64})`:
//   DG `dg` (0..3) has 16 scalars duplicated in pairs: Grp0=[s0,s0..s7,s7], Grp1=[s8,s8..s15,s15].
//   Broadcasts (dg, grp) across all 8 groups -> `v_bf16_shuffle_b(out, 0x80 | (2*k))` extracts scalar k in 0..7!
static inline __attribute__((unused)) bfloat128 v3_bf16_bcast64_8(bfloat128 v, int dg, int grp) {
    bfloat128 d = v_bf16_mov_dual_group_all_b(v, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, q4_undef_bf16(), dg == 0, 0);
    d = v_bf16_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, d, dg == 1, 0);
    d = v_bf16_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, d, dg == 2, 0);
    d = v_bf16_mov_dual_group_all_b(v, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, d, dg == 3, 0);
    bfloat128 r = v_bf16_mov_group_b(d, DM_ALL_MASK, V3_GRP_BCAST0, d, grp == 0, 0);
    return v_bf16_mov_group_b(d, DM_ALL_MASK, V3_GRP_BCAST1, r, grp != 0, 0);
}
#endif

#if (Q4_GDNV3_MODE_MASK & 0x56)
static inline __attribute__((unused)) float64 v3_rep_dg(float64 v, int dg) {
    if (dg == 0) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), q4_undef_f32());
    if (dg == 1) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), q4_undef_f32());
    if (dg == 2) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), q4_undef_f32());
    return              v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), q4_undef_f32());
}

static inline __attribute__((unused)) float64 v3_bcast_lane64(float64 v, int idx) {
    const float64 grp = v3_rep_dg(v, idx >> 4);
    const uchar256 dir = (uchar256)(0x80 | (idx & 7) | ((idx & 8) << 2));
    return v_f32_shuffle_b(grp, dir, 0, q4_undef_f32());
}

// Compact deg-3 dual-issue float128 exp(x) for ANY x in [-87, +87] (clamped safely to [0, 253] exponent, <2e-4 rel err!)
#define V3_EXP_NEG_X2_PAIR(DA, DB, EA, EB) do {                                                       \
    const float64 kl2_ = 1.44269504088896341f;                                                        \
    const float64 kc3_ = 0.0555041087f;                                                               \
    const float128 taa_ = v_f32_madd_x2_vvsv_b((DA), kl2_, 127.0f, kl2_, 0);                          \
    const float128 tab_ = v_f32_madd_x2_vvsv_b((DB), kl2_, 127.0f, kl2_, 0);                          \
    const float128 ta_  = {v_f32_max_b(taa_.v1, 0.0f), v_f32_max_b(taa_.v2, 0.0f)};                   \
    const float128 tb_  = {v_f32_max_b(tab_.v1, 0.0f), v_f32_max_b(tab_.v2, 0.0f)};                   \
    const int128 na_ = {v_convert_f32_to_i32_b(ta_.v1, SW_RHNE), v_convert_f32_to_i32_b(ta_.v2, SW_RHNE)}; \
    const int128 nb_ = {v_convert_f32_to_i32_b(tb_.v1, SW_RHNE), v_convert_f32_to_i32_b(tb_.v2, SW_RHNE)}; \
    const float128 nfa_ = v_convert_i32_to_f32_x2_b(na_, 0);                                          \
    const float128 nfb_ = v_convert_i32_to_f32_x2_b(nb_, 0);                                          \
    const float128 fa_  = v_f32_sub_x2_b(ta_, nfa_.v1, nfa_.v2);                                      \
    const float128 fb_  = v_f32_sub_x2_b(tb_, nfb_.v1, nfb_.v2);                                      \
    float128 pa_ = v_f32_madd_x2_vvsv_b(fa_, kc3_, 0.2402265070f, kc3_, 0);                           \
    float128 pb_ = v_f32_madd_x2_vvsv_b(fb_, kc3_, 0.2402265070f, kc3_, 0);                           \
    pa_ = v_f32_madd_x2_vvsv_b(pa_, fa_.v1, 0.6931471806f, fa_.v2, 0);                                \
    pb_ = v_f32_madd_x2_vvsv_b(pb_, fb_.v1, 0.6931471806f, fb_.v2, 0);                                \
    pa_ = v_f32_madd_x2_vvsv_b(pa_, fa_.v1, 1.0f,          fa_.v2, 0);                                \
    pb_ = v_f32_madd_x2_vvsv_b(pb_, fb_.v1, 1.0f,          fb_.v2, 0);                                \
    (EA) = v_f32_mul_x2_b(pa_, as_float64(na_.v1 << 23), as_float64(na_.v2 << 23));                   \
    (EB) = v_f32_mul_x2_b(pb_, as_float64(nb_.v1 << 23), as_float64(nb_.v2 << 23));                   \
} while (0)

static inline __attribute__((unused)) float128 v3_exp_any_x2(float128 x) {
    const float64 kl2 = 1.44269504088896341f;
    const float64 kc3 = 0.0555041087f;
    const float128 ta = v_f32_madd_x2_vvsv_b(x, kl2, 127.0f, kl2, 0);
    const float128 t  = {v_f32_min_b(v_f32_max_b(ta.v1, 0.0f), 253.0f),
                         v_f32_min_b(v_f32_max_b(ta.v2, 0.0f), 253.0f)};
    const int128 n    = {v_convert_f32_to_i32_b(t.v1, SW_RHNE), v_convert_f32_to_i32_b(t.v2, SW_RHNE)};
    const float128 nf = v_convert_i32_to_f32_x2_b(n, 0);
    const float128 f  = v_f32_sub_x2_b(t, nf.v1, nf.v2);
    float128 p = v_f32_madd_x2_vvsv_b(f, kc3, 0.2402265070f, kc3, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.6931471806f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 1.0f,          f.v2, 0);
    return v_f32_mul_x2_b(p, as_float64(n.v1 << 23), as_float64(n.v2 << 23));
}

// Compact deg-3 dual-issue float128 exp(x <= 0) (2 rows of 64 FP32 lanes, subnormal-safe down to 0!)
static inline __attribute__((unused)) float128 v3_exp_neg_x2(float128 x) {
    const float64 kl2 = 1.44269504088896341f;
    const float64 kc3 = 0.0555041087f;
    const float128 ta = v_f32_madd_x2_vvsv_b(x, kl2, 127.0f, kl2, 0);
    const float128 t  = {v_f32_max_b(ta.v1, 0.0f), v_f32_max_b(ta.v2, 0.0f)};
    const int128 n    = {v_convert_f32_to_i32_b(t.v1, SW_RHNE), v_convert_f32_to_i32_b(t.v2, SW_RHNE)};
    const float128 nf = v_convert_i32_to_f32_x2_b(n, 0);
    const float128 f  = v_f32_sub_x2_b(t, nf.v1, nf.v2);
    float128 p = v_f32_madd_x2_vvsv_b(f, kc3, 0.2402265070f, kc3, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 0.6931471806f, f.v2, 0);
    p = v_f32_madd_x2_vvsv_b(p, f.v1, 1.0f,          f.v2, 0);
    return v_f32_mul_x2_b(p, as_float64(n.v1 << 23), as_float64(n.v2 << 23));
}
#endif

#if (Q4_GDNV3_MODE_MASK & 0x46)
static inline __attribute__((unused)) float64 v3_rep_dg_dyn(float64 v, int dg) {
    float64 g = v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), q4_undef_f32(), dg == 0, 0);
    g = v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), g, dg == 1, 0);
    g = v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), g, dg == 2, 0);
    return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), g, dg == 3, 0);
}

// 4-vector (512-lane!) interleaved 10-op BF16 Deg-3 Minimax exp(d) for d in [-88, 0] (ZERO NOPs, exact 0 at -88!)
#if (Q4_GDNV3_MODE_MASK & 0x06)
#define V3_EXP_NEG_BF16_4(D0, D1, D2, D3, KC2, KLN2, KONE, E0, E1, E2, E3) do {                       \
    const bfloat128 t0_ = v_bf16_mul_b((D0), (bf16)1.44269504f);                                      \
    const bfloat128 t1_ = v_bf16_mul_b((D1), (bf16)1.44269504f);                                      \
    const bfloat128 t2_ = v_bf16_mul_b((D2), (bf16)1.44269504f);                                      \
    const bfloat128 t3_ = v_bf16_mul_b((D3), (bf16)1.44269504f);                                      \
    const short128  n0_ = v_convert_bf16_to_i16_b(t0_, SW_RHNE);                                      \
    const short128  n1_ = v_convert_bf16_to_i16_b(t1_, SW_RHNE);                                      \
    const short128  n2_ = v_convert_bf16_to_i16_b(t2_, SW_RHNE);                                      \
    const short128  n3_ = v_convert_bf16_to_i16_b(t3_, SW_RHNE);                                      \
    const bfloat128 f0_ = v_bf16_sub_b(t0_, v_convert_i16_to_bf16_b(n0_, 0));                         \
    const bfloat128 f1_ = v_bf16_sub_b(t1_, v_convert_i16_to_bf16_b(n1_, 0));                         \
    const bfloat128 f2_ = v_bf16_sub_b(t2_, v_convert_i16_to_bf16_b(n2_, 0));                         \
    const bfloat128 f3_ = v_bf16_sub_b(t3_, v_convert_i16_to_bf16_b(n3_, 0));                         \
    const bfloat128 pw0_ = as_bfloat128(v_i16_max_b(n0_ + (short128)127, (short128)0) << 7);          \
    const bfloat128 pw1_ = as_bfloat128(v_i16_max_b(n1_ + (short128)127, (short128)0) << 7);          \
    bfloat128 p0_ = v_bf16_madd_b(f0_, (bf16)0.0555f, (KC2), 0);                                      \
    bfloat128 p1_ = v_bf16_madd_b(f1_, (bf16)0.0555f, (KC2), 0);                                      \
    const bfloat128 pw2_ = as_bfloat128(v_i16_max_b(n2_ + (short128)127, (short128)0) << 7);          \
    const bfloat128 pw3_ = as_bfloat128(v_i16_max_b(n3_ + (short128)127, (short128)0) << 7);          \
    bfloat128 p2_ = v_bf16_madd_b(f2_, (bf16)0.0555f, (KC2), 0);                                      \
    bfloat128 p3_ = v_bf16_madd_b(f3_, (bf16)0.0555f, (KC2), 0);                                      \
    p0_ = v_bf16_madd_b(p0_, f0_, (KLN2), 0); p1_ = v_bf16_madd_b(p1_, f1_, (KLN2), 0);               \
    p2_ = v_bf16_madd_b(p2_, f2_, (KLN2), 0); p3_ = v_bf16_madd_b(p3_, f3_, (KLN2), 0);               \
    p0_ = v_bf16_madd_b(p0_, f0_, (KONE), 0); p1_ = v_bf16_madd_b(p1_, f1_, (KONE), 0);               \
    p2_ = v_bf16_madd_b(p2_, f2_, (KONE), 0); p3_ = v_bf16_madd_b(p3_, f3_, (KONE), 0);               \
    (E0) = v_bf16_mul_b(p0_, pw0_); (E1) = v_bf16_mul_b(p1_, pw1_);                                   \
    (E2) = v_bf16_mul_b(p2_, pw2_); (E3) = v_bf16_mul_b(p3_, pw3_);                                   \
} while (0)
#endif
#endif

#if (Q4_GDNV3_MODE_MASK & 0x56)
// 2x-interleaved dual-issue float128 Deg-3 Minimax exp(d) for d <= 0 (256 FP32 lanes, ZERO pack/unpack, ZERO NOPs!)
// Exact 0.0f for d < -88.0f (t clamped at 0 -> n=0 -> 0<<23 = 0.0f); caller ensures d <= 0.
#define V3_EXP_NEG_X2_PAIR(DA, DB, EA, EB) do {                                                       \
    const float64 kl2_ = 1.44269504088896341f;                                                        \
    const float64 kc3_ = 0.0555041087f;                                                               \
    const float128 taa_ = v_f32_madd_x2_vvsv_b((DA), kl2_, 127.0f, kl2_, 0);                          \
    const float128 tab_ = v_f32_madd_x2_vvsv_b((DB), kl2_, 127.0f, kl2_, 0);                          \
    const float128 ta_  = {v_f32_max_b(taa_.v1, 0.0f), v_f32_max_b(taa_.v2, 0.0f)};                   \
    const float128 tb_  = {v_f32_max_b(tab_.v1, 0.0f), v_f32_max_b(tab_.v2, 0.0f)};                   \
    const int128 na_ = {v_convert_f32_to_i32_b(ta_.v1, SW_RHNE), v_convert_f32_to_i32_b(ta_.v2, SW_RHNE)}; \
    const int128 nb_ = {v_convert_f32_to_i32_b(tb_.v1, SW_RHNE), v_convert_f32_to_i32_b(tb_.v2, SW_RHNE)}; \
    const float128 nfa_ = v_convert_i32_to_f32_x2_b(na_, 0);                                          \
    const float128 nfb_ = v_convert_i32_to_f32_x2_b(nb_, 0);                                          \
    const float128 fa_  = v_f32_sub_x2_b(ta_, nfa_.v1, nfa_.v2);                                      \
    const float128 fb_  = v_f32_sub_x2_b(tb_, nfb_.v1, nfb_.v2);                                      \
    float128 pa_ = v_f32_madd_x2_vvsv_b(fa_, kc3_, 0.2402265070f, kc3_, 0);                           \
    float128 pb_ = v_f32_madd_x2_vvsv_b(fb_, kc3_, 0.2402265070f, kc3_, 0);                           \
    pa_ = v_f32_madd_x2_vvsv_b(pa_, fa_.v1, 0.6931471806f, fa_.v2, 0);                                \
    pb_ = v_f32_madd_x2_vvsv_b(pb_, fb_.v1, 0.6931471806f, fb_.v2, 0);                                \
    pa_ = v_f32_madd_x2_vvsv_b(pa_, fa_.v1, 1.0f,          fa_.v2, 0);                                \
    pb_ = v_f32_madd_x2_vvsv_b(pb_, fb_.v1, 1.0f,          fb_.v2, 0);                                \
    (EA) = v_f32_mul_x2_b(pa_, as_float64(na_.v1 << 23), as_float64(na_.v2 << 23));                   \
    (EB) = v_f32_mul_x2_b(pb_, as_float64(nb_.v1 << 23), as_float64(nb_.v2 << 23));                   \
} while (0)

#define V3_EXP_ANY_X2_PAIR(DA, DB, EA, EB) do {                                                       \
    const float64 kl2_ = 1.44269504088896341f;                                                        \
    const float64 kc5_ = 0.0013333558f;                                                               \
    const float128 taa_ = v_f32_madd_x2_vvsv_b((DA), kl2_, 127.0f, kl2_, 0);                          \
    const float128 tab_ = v_f32_madd_x2_vvsv_b((DB), kl2_, 127.0f, kl2_, 0);                          \
    const float128 ta_  = {v_f32_min_b(v_f32_max_b(taa_.v1, 0.0f), 253.0f),                           \
                           v_f32_min_b(v_f32_max_b(taa_.v2, 0.0f), 253.0f)};                          \
    const float128 tb_  = {v_f32_min_b(v_f32_max_b(tab_.v1, 0.0f), 253.0f),                           \
                           v_f32_min_b(v_f32_max_b(tab_.v2, 0.0f), 253.0f)};                          \
    const int128 na_ = {v_convert_f32_to_i32_b(ta_.v1, SW_RHNE), v_convert_f32_to_i32_b(ta_.v2, SW_RHNE)}; \
    const int128 nb_ = {v_convert_f32_to_i32_b(tb_.v1, SW_RHNE), v_convert_f32_to_i32_b(tb_.v2, SW_RHNE)}; \
    const float128 nfa_ = v_convert_i32_to_f32_x2_b(na_, 0);                                          \
    const float128 nfb_ = v_convert_i32_to_f32_x2_b(nb_, 0);                                          \
    const float128 fa_  = v_f32_sub_x2_b(ta_, nfa_.v1, nfa_.v2);                                      \
    const float128 fb_  = v_f32_sub_x2_b(tb_, nfb_.v1, nfb_.v2);                                      \
    float128 pa_ = v_f32_madd_x2_vvsv_b(fa_, kc5_, 0.0096181291f, kc5_, 0);                           \
    float128 pb_ = v_f32_madd_x2_vvsv_b(fb_, kc5_, 0.0096181291f, kc5_, 0);                           \
    pa_ = v_f32_madd_x2_vvsv_b(pa_, fa_.v1, 0.0555041087f, fa_.v2, 0);                                \
    pb_ = v_f32_madd_x2_vvsv_b(pb_, fb_.v1, 0.0555041087f, fb_.v2, 0);                                \
    pa_ = v_f32_madd_x2_vvsv_b(pa_, fa_.v1, 0.2402265070f, fa_.v2, 0);                                \
    pb_ = v_f32_madd_x2_vvsv_b(pb_, fb_.v1, 0.2402265070f, fb_.v2, 0);                                \
    pa_ = v_f32_madd_x2_vvsv_b(pa_, fa_.v1, 0.6931471806f, fa_.v2, 0);                                \
    pb_ = v_f32_madd_x2_vvsv_b(pb_, fb_.v1, 0.6931471806f, fb_.v2, 0);                                \
    pa_ = v_f32_madd_x2_vvsv_b(pa_, fa_.v1, 1.0f,          fa_.v2, 0);                                \
    pb_ = v_f32_madd_x2_vvsv_b(pb_, fb_.v1, 1.0f,          fb_.v2, 0);                                \
    (EA) = v_f32_mul_x2_b(pa_, as_float64(na_.v1 << 23), as_float64(na_.v2 << 23));                   \
    (EB) = v_f32_mul_x2_b(pb_, as_float64(nb_.v1 << 23), as_float64(nb_.v2 << 23));                   \
} while (0)
#endif

#if (Q4_GDNV3_MODE_MASK & 0x09)
// Wave 2 ZERO-PACK 5-op broadcast from `v_convert_f32_to_bf16_all_b({v1, v2})`:
//   DG0=[t0,t4,...], DG1=[t1,t5,...], DG2=[t2,t6,...], DG3=[t3,t7,...]
//   shuffle(0x80) -> all lanes of DG0..3 = t0..t3; shuffle(0x81) -> all lanes of DG0..3 = t4..t7!
#define V3_GET_RK4(RP_BF, IS_HI, RK0, RK1, RK2, RK3) do {                                             \
    const bfloat128 rg_ = v_bf16_shuffle_b((RP_BF), (uchar256)((IS_HI) ? 0x81u : 0x80u), 0, q4_undef_bf16()); \
    (RK0) = v_bf16_mov_dual_group_all_b(rg_, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, q4_undef_bf16());    \
    (RK1) = v_bf16_mov_dual_group_all_b(rg_, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, q4_undef_bf16());    \
    (RK2) = v_bf16_mov_dual_group_all_b(rg_, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, q4_undef_bf16());    \
    (RK3) = v_bf16_mov_dual_group_all_b(rg_, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, q4_undef_bf16());    \
} while (0)

#define V3_PACK16_TO_4(VLM_ARR, BASE, Q0, Q1, Q2, Q3) do {                                            \
    const float64 s00_ = (VLM_ARR)[(BASE)+0],  s01_ = (VLM_ARR)[(BASE)+1],  s02_ = (VLM_ARR)[(BASE)+2],  s03_ = (VLM_ARR)[(BASE)+3];  \
    const float64 a0_ = v_f32_mov_dual_group_all_b(s01_, DM_ALL_MASK, 0,0,2,2, MkWrA(0,3,0,3), s00_); \
    const float64 b0_ = v_f32_mov_dual_group_all_b(s00_, DM_ALL_MASK, 1,1,3,3, MkWrA(3,0,3,0), s01_); \
    const float64 c0_ = v_f32_mov_dual_group_all_b(s03_, DM_ALL_MASK, 0,0,2,2, MkWrA(0,3,0,3), s02_); \
    const float64 d0_ = v_f32_mov_dual_group_all_b(s02_, DM_ALL_MASK, 1,1,3,3, MkWrA(3,0,3,0), s03_); \
    const float64 s10_ = (VLM_ARR)[(BASE)+4],  s11_ = (VLM_ARR)[(BASE)+5],  s12_ = (VLM_ARR)[(BASE)+6],  s13_ = (VLM_ARR)[(BASE)+7];  \
    const float64 a1_ = v_f32_mov_dual_group_all_b(s11_, DM_ALL_MASK, 0,0,2,2, MkWrA(0,3,0,3), s10_); \
    const float64 b1_ = v_f32_mov_dual_group_all_b(s10_, DM_ALL_MASK, 1,1,3,3, MkWrA(3,0,3,0), s11_); \
    const float64 c1_ = v_f32_mov_dual_group_all_b(s13_, DM_ALL_MASK, 0,0,2,2, MkWrA(0,3,0,3), s12_); \
    const float64 d1_ = v_f32_mov_dual_group_all_b(s12_, DM_ALL_MASK, 1,1,3,3, MkWrA(3,0,3,0), s13_); \
    const float64 p0a_ = a0_ + b0_, p0b_ = c0_ + d0_;                                                 \
    const float64 s20_ = (VLM_ARR)[(BASE)+8],  s21_ = (VLM_ARR)[(BASE)+9],  s22_ = (VLM_ARR)[(BASE)+10], s23_ = (VLM_ARR)[(BASE)+11]; \
    const float64 a2_ = v_f32_mov_dual_group_all_b(s21_, DM_ALL_MASK, 0,0,2,2, MkWrA(0,3,0,3), s20_); \
    const float64 b2_ = v_f32_mov_dual_group_all_b(s20_, DM_ALL_MASK, 1,1,3,3, MkWrA(3,0,3,0), s21_); \
    const float64 c2_ = v_f32_mov_dual_group_all_b(s23_, DM_ALL_MASK, 0,0,2,2, MkWrA(0,3,0,3), s22_); \
    const float64 d2_ = v_f32_mov_dual_group_all_b(s22_, DM_ALL_MASK, 1,1,3,3, MkWrA(3,0,3,0), s23_); \
    const float64 p1a_ = a1_ + b1_, p1b_ = c1_ + d1_;                                                 \
    const float64 s30_ = (VLM_ARR)[(BASE)+12], s31_ = (VLM_ARR)[(BASE)+13], s32_ = (VLM_ARR)[(BASE)+14], s33_ = (VLM_ARR)[(BASE)+15]; \
    const float64 a3_ = v_f32_mov_dual_group_all_b(s31_, DM_ALL_MASK, 0,0,2,2, MkWrA(0,3,0,3), s30_); \
    const float64 b3_ = v_f32_mov_dual_group_all_b(s30_, DM_ALL_MASK, 1,1,3,3, MkWrA(3,0,3,0), s31_); \
    const float64 c3_ = v_f32_mov_dual_group_all_b(s33_, DM_ALL_MASK, 0,0,2,2, MkWrA(0,3,0,3), s32_); \
    const float64 d3_ = v_f32_mov_dual_group_all_b(s32_, DM_ALL_MASK, 1,1,3,3, MkWrA(3,0,3,0), s33_); \
    const float64 p2a_ = a2_ + b2_, p2b_ = c2_ + d2_;                                                 \
    const float64 e0_ = v_f32_mov_dual_group_all_b(p0b_, DM_ALL_MASK, 0,1,0,1, MkWrA(0,0,3,3), p0a_); \
    const float64 f0_ = v_f32_mov_dual_group_all_b(p0a_, DM_ALL_MASK, 2,3,2,3, MkWrA(3,3,0,0), p0b_); \
    const float64 e1_ = v_f32_mov_dual_group_all_b(p1b_, DM_ALL_MASK, 0,1,0,1, MkWrA(0,0,3,3), p1a_); \
    const float64 f1_ = v_f32_mov_dual_group_all_b(p1a_, DM_ALL_MASK, 2,3,2,3, MkWrA(3,3,0,0), p1b_); \
    const float64 p3a_ = a3_ + b3_, p3b_ = c3_ + d3_;                                                 \
    const float64 e2_ = v_f32_mov_dual_group_all_b(p2b_, DM_ALL_MASK, 0,1,0,1, MkWrA(0,0,3,3), p2a_); \
    const float64 f2_ = v_f32_mov_dual_group_all_b(p2a_, DM_ALL_MASK, 2,3,2,3, MkWrA(3,3,0,0), p2b_); \
    (Q0) = e0_ + f0_; (Q1) = e1_ + f1_;                                                               \
    const float64 e3_ = v_f32_mov_dual_group_all_b(p3b_, DM_ALL_MASK, 0,1,0,1, MkWrA(0,0,3,3), p3a_); \
    const float64 f3_ = v_f32_mov_dual_group_all_b(p3a_, DM_ALL_MASK, 2,3,2,3, MkWrA(3,3,0,0), p3b_); \
    (Q2) = e2_ + f2_; (Q3) = e3_ + f3_;                                                               \
} while (0)

// 4x-interleaved float128 x2 reduction + 2-NR FP32 rsqrt(sum * SCALE_V + EPS) across 32 tokens (ZERO NOPs!)
#define V3_REDUCE_RSQRT_32TOK(QA, QB, QC, QD, SCALE_V, EPS, M4, M2, M1, OA, OB, OC, OD) do {          \
    float128 q0_ = (QA), q1_ = (QB), q2_ = (QC), q3_ = (QD);                                          \
    float64 t0_, t1_, t2_, t3_;                                                                       \
    t0_ = v_f32_mov_group_b(q0_.v1, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32()); t1_ = v_f32_mov_group_b(q0_.v2, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32()); \
    t2_ = v_f32_mov_group_b(q1_.v1, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32()); t3_ = v_f32_mov_group_b(q1_.v2, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32()); \
    q0_ = v_f32_add_x2_b(q0_, t0_, t1_); q1_ = v_f32_add_x2_b(q1_, t2_, t3_);                         \
    t0_ = v_f32_mov_group_b(q2_.v1, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32()); t1_ = v_f32_mov_group_b(q2_.v2, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32()); \
    t2_ = v_f32_mov_group_b(q3_.v1, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32()); t3_ = v_f32_mov_group_b(q3_.v2, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32()); \
    q2_ = v_f32_add_x2_b(q2_, t0_, t1_); q3_ = v_f32_add_x2_b(q3_, t2_, t3_);                         \
    t0_ = v_f32_shuffle_b(q0_.v1, (M4), 0, q4_undef_f32()); t1_ = v_f32_shuffle_b(q0_.v2, (M4), 0, q4_undef_f32()); \
    t2_ = v_f32_shuffle_b(q1_.v1, (M4), 0, q4_undef_f32()); t3_ = v_f32_shuffle_b(q1_.v2, (M4), 0, q4_undef_f32()); \
    q0_ = v_f32_add_x2_b(q0_, t0_, t1_); q1_ = v_f32_add_x2_b(q1_, t2_, t3_);                         \
    t0_ = v_f32_shuffle_b(q2_.v1, (M4), 0, q4_undef_f32()); t1_ = v_f32_shuffle_b(q2_.v2, (M4), 0, q4_undef_f32()); \
    t2_ = v_f32_shuffle_b(q3_.v1, (M4), 0, q4_undef_f32()); t3_ = v_f32_shuffle_b(q3_.v2, (M4), 0, q4_undef_f32()); \
    q2_ = v_f32_add_x2_b(q2_, t0_, t1_); q3_ = v_f32_add_x2_b(q3_, t2_, t3_);                         \
    t0_ = v_f32_shuffle_b(q0_.v1, (M2), 0, q4_undef_f32()); t1_ = v_f32_shuffle_b(q0_.v2, (M2), 0, q4_undef_f32()); \
    t2_ = v_f32_shuffle_b(q1_.v1, (M2), 0, q4_undef_f32()); t3_ = v_f32_shuffle_b(q1_.v2, (M2), 0, q4_undef_f32()); \
    q0_ = v_f32_add_x2_b(q0_, t0_, t1_); q1_ = v_f32_add_x2_b(q1_, t2_, t3_);                         \
    t0_ = v_f32_shuffle_b(q2_.v1, (M2), 0, q4_undef_f32()); t1_ = v_f32_shuffle_b(q2_.v2, (M2), 0, q4_undef_f32()); \
    t2_ = v_f32_shuffle_b(q3_.v1, (M2), 0, q4_undef_f32()); t3_ = v_f32_shuffle_b(q3_.v2, (M2), 0, q4_undef_f32()); \
    q2_ = v_f32_add_x2_b(q2_, t0_, t1_); q3_ = v_f32_add_x2_b(q3_, t2_, t3_);                         \
    t0_ = v_f32_shuffle_b(q0_.v1, (M1), 0, q4_undef_f32()); t1_ = v_f32_shuffle_b(q0_.v2, (M1), 0, q4_undef_f32()); \
    t2_ = v_f32_shuffle_b(q1_.v1, (M1), 0, q4_undef_f32()); t3_ = v_f32_shuffle_b(q1_.v2, (M1), 0, q4_undef_f32()); \
    q0_ = v_f32_add_x2_b(q0_, t0_, t1_); q1_ = v_f32_add_x2_b(q1_, t2_, t3_);                         \
    t0_ = v_f32_shuffle_b(q2_.v1, (M1), 0, q4_undef_f32()); t1_ = v_f32_shuffle_b(q2_.v2, (M1), 0, q4_undef_f32()); \
    t2_ = v_f32_shuffle_b(q3_.v1, (M1), 0, q4_undef_f32()); t3_ = v_f32_shuffle_b(q3_.v2, (M1), 0, q4_undef_f32()); \
    q2_ = v_f32_add_x2_b(q2_, t0_, t1_); q3_ = v_f32_add_x2_b(q3_, t2_, t3_);                         \
    const float64 ks_ = (SCALE_V), kh_ = 0.5f;                                                        \
    q0_ = v_f32_madd_x2_vvsv_b(q0_, ks_, (EPS), ks_, 0); q1_ = v_f32_madd_x2_vvsv_b(q1_, ks_, (EPS), ks_, 0); \
    q2_ = v_f32_madd_x2_vvsv_b(q2_, ks_, (EPS), ks_, 0); q3_ = v_f32_madd_x2_vvsv_b(q3_, ks_, (EPS), ks_, 0); \
    const float128 h0_ = v_f32_mul_x2_b(q0_, kh_, kh_), h1_ = v_f32_mul_x2_b(q1_, kh_, kh_);          \
    const float128 h2_ = v_f32_mul_x2_b(q2_, kh_, kh_), h3_ = v_f32_mul_x2_b(q3_, kh_, kh_);          \
    float128 e0_ = {as_float64((int64)0x5f375a86 - (as_int64(q0_.v1) >> 1)), as_float64((int64)0x5f375a86 - (as_int64(q0_.v2) >> 1))}; \
    float128 e1_ = {as_float64((int64)0x5f375a86 - (as_int64(q1_.v1) >> 1)), as_float64((int64)0x5f375a86 - (as_int64(q1_.v2) >> 1))}; \
    float128 e2_ = {as_float64((int64)0x5f375a86 - (as_int64(q2_.v1) >> 1)), as_float64((int64)0x5f375a86 - (as_int64(q2_.v2) >> 1))}; \
    float128 e3_ = {as_float64((int64)0x5f375a86 - (as_int64(q3_.v1) >> 1)), as_float64((int64)0x5f375a86 - (as_int64(q3_.v2) >> 1))}; \
    float128 s0_ = v_f32_mul_x2_b(e0_, e0_.v1, e0_.v2), s1_ = v_f32_mul_x2_b(e1_, e1_.v1, e1_.v2);    \
    float128 s2_ = v_f32_mul_x2_b(e2_, e2_.v1, e2_.v2), s3_ = v_f32_mul_x2_b(e3_, e3_.v1, e3_.v2);    \
    float128 r0_ = v_f32_madd_x2_vvsv_b(h0_, s0_.v1, 1.5f, s0_.v2, SW_NEG);                           \
    float128 r1_ = v_f32_madd_x2_vvsv_b(h1_, s1_.v1, 1.5f, s1_.v2, SW_NEG);                           \
    float128 r2_ = v_f32_madd_x2_vvsv_b(h2_, s2_.v1, 1.5f, s2_.v2, SW_NEG);                           \
    float128 r3_ = v_f32_madd_x2_vvsv_b(h3_, s3_.v1, 1.5f, s3_.v2, SW_NEG);                           \
    e0_ = v_f32_mul_x2_b(e0_, r0_.v1, r0_.v2); e1_ = v_f32_mul_x2_b(e1_, r1_.v1, r1_.v2);             \
    e2_ = v_f32_mul_x2_b(e2_, r2_.v1, r2_.v2); e3_ = v_f32_mul_x2_b(e3_, r3_.v1, r3_.v2);             \
    s0_ = v_f32_mul_x2_b(e0_, e0_.v1, e0_.v2); s1_ = v_f32_mul_x2_b(e1_, e1_.v1, e1_.v2);             \
    s2_ = v_f32_mul_x2_b(e2_, e2_.v1, e2_.v2); s3_ = v_f32_mul_x2_b(e3_, e3_.v1, e3_.v2);             \
    r0_ = v_f32_madd_x2_vvsv_b(h0_, s0_.v1, 1.5f, s0_.v2, SW_NEG);                                    \
    r1_ = v_f32_madd_x2_vvsv_b(h1_, s1_.v1, 1.5f, s1_.v2, SW_NEG);                                    \
    r2_ = v_f32_madd_x2_vvsv_b(h2_, s2_.v1, 1.5f, s2_.v2, SW_NEG);                                    \
    r3_ = v_f32_madd_x2_vvsv_b(h3_, s3_.v1, 1.5f, s3_.v2, SW_NEG);                                    \
    (OA) = v_f32_mul_x2_b(e0_, r0_.v1, r0_.v2); (OB) = v_f32_mul_x2_b(e1_, r1_.v1, r1_.v2);           \
    (OC) = v_f32_mul_x2_b(e2_, r2_.v1, r2_.v2); (OD) = v_f32_mul_x2_b(e3_, r3_.v1, r3_.v2);           \
} while (0)
#endif

#if (Q4_GDNV3_MODE_MASK & 0x10)
#define V3_PREFIX_SUM64_2(V0, V1, MS1, MS2, MS4, P1, P2, P4, PH8, P16, P32, P48) do {                 \
    (V0) += v_f32_mov_vb(v_f32_shuffle_b((V0), (MS1), 0, q4_undef_f32()), 0, (float64)0.0f, (P1), 0); \
    (V1) += v_f32_mov_vb(v_f32_shuffle_b((V1), (MS1), 0, q4_undef_f32()), 0, (float64)0.0f, (P1), 0); \
    (V0) += v_f32_mov_vb(v_f32_shuffle_b((V0), (MS2), 0, q4_undef_f32()), 0, (float64)0.0f, (P2), 0); \
    (V1) += v_f32_mov_vb(v_f32_shuffle_b((V1), (MS2), 0, q4_undef_f32()), 0, (float64)0.0f, (P2), 0); \
    (V0) += v_f32_mov_vb(v_f32_shuffle_b((V0), (MS4), 0, q4_undef_f32()), 0, (float64)0.0f, (P4), 0); \
    (V1) += v_f32_mov_vb(v_f32_shuffle_b((V1), (MS4), 0, q4_undef_f32()), 0, (float64)0.0f, (P4), 0); \
    const float64 g7_0_ = v_f32_shuffle_b((V0), (uchar256)135, 0, q4_undef_f32());                    \
    const float64 g7_1_ = v_f32_shuffle_b((V1), (uchar256)135, 0, q4_undef_f32());                    \
    (V0) += v_f32_mov_vb(g7_0_, 0, (float64)0.0f, (PH8), 0);                                          \
    (V1) += v_f32_mov_vb(g7_1_, 0, (float64)0.0f, (PH8), 0);                                          \
    const float64 d15_0_ = v_f32_shuffle_b((V0), (uchar256)167, 0, q4_undef_f32());                   \
    const float64 d15_1_ = v_f32_shuffle_b((V1), (uchar256)167, 0, q4_undef_f32());                   \
    const float64 d0_0_ = v_f32_mov_dual_group_all_b(d15_0_, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3,3,3,3), q4_undef_f32()); \
    const float64 d0_1_ = v_f32_mov_dual_group_all_b(d15_1_, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3,3,3,3), q4_undef_f32()); \
    const float64 d1_0_ = v_f32_mov_dual_group_all_b(d15_0_, DM_ALL_MASK, 1, 1, 1, 1, MkWrA(3,3,3,3), q4_undef_f32()); \
    const float64 d1_1_ = v_f32_mov_dual_group_all_b(d15_1_, DM_ALL_MASK, 1, 1, 1, 1, MkWrA(3,3,3,3), q4_undef_f32()); \
    const float64 d2_0_ = v_f32_mov_dual_group_all_b(d15_0_, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3,3,3,3), q4_undef_f32()); \
    const float64 d2_1_ = v_f32_mov_dual_group_all_b(d15_1_, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3,3,3,3), q4_undef_f32()); \
    (V0) += v_f32_mov_vb(d0_0_, 0, (float64)0.0f, (P16), 0);                                          \
    (V1) += v_f32_mov_vb(d0_1_, 0, (float64)0.0f, (P16), 0);                                          \
    (V0) += v_f32_mov_vb(d1_0_, 0, (float64)0.0f, (P32), 0);                                          \
    (V1) += v_f32_mov_vb(d1_1_, 0, (float64)0.0f, (P32), 0);                                          \
    (V0) += v_f32_mov_vb(d2_0_, 0, (float64)0.0f, (P48), 0);                                          \
    (V1) += v_f32_mov_vb(d2_1_, 0, (float64)0.0f, (P48), 0);                                          \
} while (0)

#define V3_SIG_SP_INTERLEAVED(B, AD, OUT_BV, OUT_SP) do {                                             \
    const float64 knl2_ = -1.44269504088896341f;                                                      \
    const float64 kc5_  =  0.0013333558f;                                                             \
    const float128 b_   = (B), ad_ = (AD);                                                            \
    const float128 bc_  = {v_f32_min_b(v_f32_max_b(b_.v1, -87.0f), 87.0f),                            \
                           v_f32_min_b(v_f32_max_b(b_.v2, -87.0f), 87.0f)};                           \
    const float128 ax_  = {v_f32_abs_b(ad_.v1), v_f32_abs_b(ad_.v2)};                                 \
    const float128 pos_ = {v_f32_max_b(ad_.v1, 0.0f), v_f32_max_b(ad_.v2, 0.0f)};                     \
    float128 tb_ = v_f32_madd_x2_vvsv_b(bc_, knl2_, 127.0f, knl2_, 0);                                \
    float128 ta_ = v_f32_madd_x2_vvsv_b(ax_, knl2_, 127.0f, knl2_, 0);                                \
    tb_.v1 = v_f32_max_b(tb_.v1, 0.0f); tb_.v2 = v_f32_max_b(tb_.v2, 0.0f);                           \
    ta_.v1 = v_f32_max_b(ta_.v1, 0.0f); ta_.v2 = v_f32_max_b(ta_.v2, 0.0f);                           \
    const int128 nb_ = {v_convert_f32_to_i32_b(tb_.v1, SW_RHNE), v_convert_f32_to_i32_b(tb_.v2, SW_RHNE)}; \
    const int128 na_ = {v_convert_f32_to_i32_b(ta_.v1, SW_RHNE), v_convert_f32_to_i32_b(ta_.v2, SW_RHNE)}; \
    const float128 nfb_ = v_convert_i32_to_f32_x2_b(nb_, 0);                                          \
    const float128 nfa_ = v_convert_i32_to_f32_x2_b(na_, 0);                                          \
    const float128 fb_  = v_f32_sub_x2_b(tb_, nfb_.v1, nfb_.v2);                                      \
    const float128 fa_  = v_f32_sub_x2_b(ta_, nfa_.v1, nfa_.v2);                                      \
    float128 pb_ = v_f32_madd_x2_vvsv_b(fb_, kc5_, 0.0096181291f, kc5_, 0);                           \
    float128 pa_ = v_f32_madd_x2_vvsv_b(fa_, kc5_, 0.0096181291f, kc5_, 0);                           \
    pb_ = v_f32_madd_x2_vvsv_b(pb_, fb_.v1, 0.0555041087f, fb_.v2, 0);                                \
    pa_ = v_f32_madd_x2_vvsv_b(pa_, fa_.v1, 0.0555041087f, fa_.v2, 0);                                \
    pb_ = v_f32_madd_x2_vvsv_b(pb_, fb_.v1, 0.2402265070f, fb_.v2, 0);                                \
    pa_ = v_f32_madd_x2_vvsv_b(pa_, fa_.v1, 0.2402265070f, fa_.v2, 0);                                \
    pb_ = v_f32_madd_x2_vvsv_b(pb_, fb_.v1, 0.6931471806f, fb_.v2, 0);                                \
    pa_ = v_f32_madd_x2_vvsv_b(pa_, fa_.v1, 0.6931471806f, fa_.v2, 0);                                \
    pb_ = v_f32_madd_x2_vvsv_b(pb_, fb_.v1, 1.0f,          fb_.v2, 0);                                \
    pa_ = v_f32_madd_x2_vvsv_b(pa_, fa_.v1, 1.0f,          fa_.v2, 0);                                \
    const float128 db_ = v_f32_madd_x2_vvsv_b(pb_, as_float64(nb_.v1 << 23), 1.0f, as_float64(nb_.v2 << 23), 0); \
    const float128 u_  = v_f32_mul_x2_b(pa_, as_float64(na_.v1 << 23), as_float64(na_.v2 << 23));     \
    const float128 da_ = v_f32_add_x2_b(u_, (float64)2.0f, (float64)2.0f);                            \
    float128 eb_ = {as_float64((int64)0x7ef311c3 - as_int64(db_.v1)), as_float64((int64)0x7ef311c3 - as_int64(db_.v2))}; \
    float128 ea_ = {as_float64((int64)0x7ef311c3 - as_int64(da_.v1)), as_float64((int64)0x7ef311c3 - as_int64(da_.v2))}; \
    float128 rb_ = v_f32_madd_x2_vvsv_b(db_, eb_.v1, 2.0f, eb_.v2, SW_NEG);                           \
    float128 ra_ = v_f32_madd_x2_vvsv_b(da_, ea_.v1, 2.0f, ea_.v2, SW_NEG);                           \
    eb_ = v_f32_mul_x2_b(eb_, rb_.v1, rb_.v2); ea_ = v_f32_mul_x2_b(ea_, ra_.v1, ra_.v2);             \
    rb_ = v_f32_madd_x2_vvsv_b(db_, eb_.v1, 2.0f, eb_.v2, SW_NEG);                                    \
    ra_ = v_f32_madd_x2_vvsv_b(da_, ea_.v1, 2.0f, ea_.v2, SW_NEG);                                    \
    eb_ = v_f32_mul_x2_b(eb_, rb_.v1, rb_.v2); ea_ = v_f32_mul_x2_b(ea_, ra_.v1, ra_.v2);             \
    rb_ = v_f32_madd_x2_vvsv_b(db_, eb_.v1, 1.0f, eb_.v2, SW_NEG);                                    \
    ra_ = v_f32_madd_x2_vvsv_b(da_, ea_.v1, 1.0f, ea_.v2, SW_NEG);                                    \
    (OUT_BV) = v_f32_mac_x2_b(eb_, rb_.v1, rb_.v2, eb_, 0);                                           \
    const float128 rcpa_ = v_f32_mac_x2_b(ea_, ra_.v1, ra_.v2, ea_, 0);                               \
    const float128 t_   = v_f32_mul_x2_b(u_, rcpa_.v1, rcpa_.v2);                                     \
    const float128 t2_  = v_f32_mul_x2_b(t_, t_.v1, t_.v2);                                           \
    const float64 c11_  = 1.0f / 11.0f;                                                               \
    float128 p_ = v_f32_madd_x2_vvsv_b(t2_, c11_, 1.0f / 9.0f, c11_, 0);                              \
    p_ = v_f32_madd_x2_vvsv_b(p_, t2_.v1, 1.0f / 7.0f, t2_.v2, 0);                                    \
    p_ = v_f32_madd_x2_vvsv_b(p_, t2_.v1, 1.0f / 5.0f, t2_.v2, 0);                                    \
    p_ = v_f32_madd_x2_vvsv_b(p_, t2_.v1, 1.0f / 3.0f, t2_.v2, 0);                                    \
    p_ = v_f32_madd_x2_vvsv_b(p_, t2_.v1, 1.0f,        t2_.v2, 0);                                    \
    const float128 lp_ = v_f32_mul_x2_b(v_f32_add_x2_b(t_, t_.v1, t_.v2), p_.v1, p_.v2);              \
    const float128 lp_c_ = {v_f32_sel_grt_f32_b(ax_.v1, 20.0f, 0.0f, lp_.v1),                         \
                            v_f32_sel_grt_f32_b(ax_.v2, 20.0f, 0.0f, lp_.v2)};                        \
    (OUT_SP) = v_f32_add_x2_b(pos_, lp_c_.v1, lp_c_.v2);                                              \
} while (0)
#endif

#if (Q4_GDNV3_MODE_MASK & 0x42)
#define V3_TRIL_MAC8_X2_ARR(ARR, SRC, BASE, M0, M1, M2, M3, M4, M5, M6, M7) do {                      \
    const float64 u0_ = v_f32_shuffle_b((SRC), (M0), 0, q4_undef_f32());                              \
    const float64 u1_ = v_f32_shuffle_b((SRC), (M1), 0, q4_undef_f32());                              \
    const float64 u2_ = v_f32_shuffle_b((SRC), (M2), 0, q4_undef_f32());                              \
    const float64 u3_ = v_f32_shuffle_b((SRC), (M3), 0, q4_undef_f32());                              \
    acc0 = v_f32_mac_x2_b((float128){(ARR)[(BASE) + 0], (ARR)[(BASE) + 1]}, u0_, u1_, acc0, 0);       \
    acc1 = v_f32_mac_x2_b((float128){(ARR)[(BASE) + 2], (ARR)[(BASE) + 3]}, u2_, u3_, acc1, 0);       \
    const float64 u4_ = v_f32_shuffle_b((SRC), (M4), 0, q4_undef_f32());                              \
    const float64 u5_ = v_f32_shuffle_b((SRC), (M5), 0, q4_undef_f32());                              \
    const float64 u6_ = v_f32_shuffle_b((SRC), (M6), 0, q4_undef_f32());                              \
    const float64 u7_ = v_f32_shuffle_b((SRC), (M7), 0, q4_undef_f32());                              \
    acc0 = v_f32_mac_x2_b((float128){(ARR)[(BASE) + 4], (ARR)[(BASE) + 5]}, u4_, u5_, acc0, 0);       \
    acc1 = v_f32_mac_x2_b((float128){(ARR)[(BASE) + 6], (ARR)[(BASE) + 7]}, u6_, u7_, acc1, 0);       \
} while (0)

#define V3_TRIL_MAC8_2PAIR(ARR, SA, SB, BASE, M0, M1, M2, M3, M4, M5, M6, M7) do {                    \
    const float128 r01_ = {(ARR)[(BASE) + 0], (ARR)[(BASE) + 1]};                                     \
    const float128 r23_ = {(ARR)[(BASE) + 2], (ARR)[(BASE) + 3]};                                     \
    const float64 a0_ = v_f32_shuffle_b((SA), (M0), 0, q4_undef_f32()), a1_ = v_f32_shuffle_b((SA), (M1), 0, q4_undef_f32()); \
    const float64 b0_ = v_f32_shuffle_b((SB), (M0), 0, q4_undef_f32()), b1_ = v_f32_shuffle_b((SB), (M1), 0, q4_undef_f32()); \
    acc0a = v_f32_mac_x2_b(r01_, a0_, a1_, acc0a, 0); acc0b = v_f32_mac_x2_b(r01_, b0_, b1_, acc0b, 0); \
    const float64 a2_ = v_f32_shuffle_b((SA), (M2), 0, q4_undef_f32()), a3_ = v_f32_shuffle_b((SA), (M3), 0, q4_undef_f32()); \
    const float64 b2_ = v_f32_shuffle_b((SB), (M2), 0, q4_undef_f32()), b3_ = v_f32_shuffle_b((SB), (M3), 0, q4_undef_f32()); \
    acc1a = v_f32_mac_x2_b(r23_, a2_, a3_, acc1a, 0); acc1b = v_f32_mac_x2_b(r23_, b2_, b3_, acc1b, 0); \
    const float128 r45_ = {(ARR)[(BASE) + 4], (ARR)[(BASE) + 5]};                                     \
    const float128 r67_ = {(ARR)[(BASE) + 6], (ARR)[(BASE) + 7]};                                     \
    const float64 a4_ = v_f32_shuffle_b((SA), (M4), 0, q4_undef_f32()), a5_ = v_f32_shuffle_b((SA), (M5), 0, q4_undef_f32()); \
    const float64 b4_ = v_f32_shuffle_b((SB), (M4), 0, q4_undef_f32()), b5_ = v_f32_shuffle_b((SB), (M5), 0, q4_undef_f32()); \
    acc0a = v_f32_mac_x2_b(r45_, a4_, a5_, acc0a, 0); acc0b = v_f32_mac_x2_b(r45_, b4_, b5_, acc0b, 0); \
    const float64 a6_ = v_f32_shuffle_b((SA), (M6), 0, q4_undef_f32()), a7_ = v_f32_shuffle_b((SA), (M7), 0, q4_undef_f32()); \
    const float64 b6_ = v_f32_shuffle_b((SB), (M6), 0, q4_undef_f32()), b7_ = v_f32_shuffle_b((SB), (M7), 0, q4_undef_f32()); \
    acc1a = v_f32_mac_x2_b(r67_, a6_, a7_, acc1a, 0); acc1b = v_f32_mac_x2_b(r67_, b6_, b7_, acc1b, 0); \
} while (0)
#endif

void main(tensor in0, tensor in1, tensor in2, tensor in3,
          tensor in4, tensor in5, tensor in6, tensor in7, tensor in8,
          tensor out0, tensor out1, tensor out2, tensor out3,
          tensor out4, tensor out5, tensor out6,
          float l2_eps, float norm_eps, int param_n, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode = flags & 7;
    const uint64 u_lanes = read_lane_id_4b_b();
    const int64 i_lanes = as_int64(u_lanes);
    (void)mode; (void)l2_eps; (void)norm_eps; (void)param_n; (void)u_lanes; (void)i_lanes;

// =====================================================================================================
// MODE 4: `ab_gcum_v3` — C=256 exact deg-5 + midpoint-factored rank-1 scalars -> [256, 32, N, 8] + meta
// =====================================================================================================
#if (Q4_GDNV3_MODE_MASK & 0x10)
    if (mode == 4) {
        const int ab_is_bf16 = flags & 32;
        const int fused_ab   = flags & 64;
        const int n_hlf      = Q4_GDNV3_C128 ? 1 : 2;
        const int col_base   = fused_ab ? 12288 : 0;
        const uint64 l8 = u_lanes & 7u;
        const uint64 gbit = (u_lanes & 8u) << 2;
        const int64 i_mod32 = i_lanes & 31;
        const uint64 ms1_u = (((l8 - 1u) & 7u) | gbit | 0x80u) * 0x01010101u;
        const uint64 ms2_u = (((l8 - 2u) & 7u) | gbit | 0x80u) * 0x01010101u;
        const uint64 ms4_u = (((l8 - 4u) & 7u) | gbit | 0x80u) * 0x01010101u;
        const uchar256 ms1 = *((const uchar256*)&ms1_u);
        const uchar256 ms2 = *((const uchar256*)&ms2_u);
        const uchar256 ms4 = *((const uchar256*)&ms4_u);
        const bool64 p1    = v_u32_cmp_geq_b(l8, (uint64)1);
        const bool64 p2    = v_u32_cmp_geq_b(l8, (uint64)2);
        const bool64 p4    = v_u32_cmp_geq_b(l8, (uint64)4);
        const bool64 p_hi8 = v_u32_cmp_neq_b(u_lanes & 8u, (uint64)0);
        const bool64 p16   = v_u32_cmp_geq_b(u_lanes, (uint64)16);
        const bool64 p32   = v_u32_cmp_geq_b(u_lanes, (uint64)32);
        const bool64 p48   = v_u32_cmp_geq_b(u_lanes, (uint64)48);
        const uint64 z_dyn = (uint64)((flags & 0x40000000) >> 30);
        const uint64 s0_u  = z_dyn + 0x80808080u;
        const uint64 s1_u  = z_dyn + 0x81818181u;
        const uint64 s2_u  = z_dyn + 0x82828282u;
        const uchar256 s0_dir = *((const uchar256*)&s0_u);
        const uchar256 s1_dir = *((const uchar256*)&s1_u);
        const uchar256 s2_dir = *((const uchar256*)&s2_u);
        const uint64 mx4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 mx2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 mx1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 mx4 = *((const uchar256*)&mx4_u);
        const uchar256 mx2 = *((const uchar256*)&mx2_u);
        const uchar256 mx1 = *((const uchar256*)&mx1_u);

        for (int item = start[1]; item < end[1]; ) {
            const int h0 = item & 31;
            const int ch = item >> 5;
            const int row_ch = Q4_GDNV3_C128 ? (ch << 7) : (ch << 8);
            const int col_h = col_base + h0;

            int M = end[1] - item;
            if (M > 3) M = 3;
            if (32 - h0 < M) M = 32 - h0;

            // Phase 1: Compact M=1..3 shared-load pack into v3_ab_vlm[24] (3x fewer HBM/L2 ld_tnsr for BOTH F32 & BF16!)
#pragma nounroll
            for (int hlf = 0; hlf < n_hlf; ++hlf) {
                const int r_base = row_ch + (hlf << 7);
                int5 c_lo = {col_h, r_base,      0, 0, 0};
                int5 c_hi = {col_h, r_base + 64, 0, 0, 0};
                float64 a0_0 = 0.0f, b0_0 = 0.0f, a1_0 = 0.0f, b1_0 = 0.0f;
                float64 a0_1 = 0.0f, b0_1 = 0.0f, a1_1 = 0.0f, b1_1 = 0.0f;
                float64 a0_2 = 0.0f, b0_2 = 0.0f, a1_2 = 0.0f, b1_2 = 0.0f;
#pragma nounroll
                for (int q = 0; q < 4; ++q) {
                    float64 ql0 = 0.0f, qh0 = 0.0f, ql1 = 0.0f, qh1 = 0.0f, ql2 = 0.0f, qh2 = 0.0f;
                    if (!ab_is_bf16) {
#pragma nounroll
                        for (int dt = 0; dt < 16; dt += 2) {
                            const float64 x0 = v_f32_ld_tnsr_b(c_lo, in0); c_lo[1] += 1;
                            const float64 x1 = v_f32_ld_tnsr_b(c_lo, in0); c_lo[1] += 1;
                            const float64 y0 = v_f32_ld_tnsr_b(c_hi, in0); c_hi[1] += 1;
                            const float64 y1 = v_f32_ld_tnsr_b(c_hi, in0); c_hi[1] += 1;
                            const bool64 pe0 = v_i32_cmp_eq_b(i_mod32, dt + 0);
                            const bool64 pe1 = v_i32_cmp_eq_b(i_mod32, dt + 1);
                            ql0 = v_f32_mov_vb(v_f32_shuffle_b(x0, s0_dir, 0, q4_undef_f32()), 0, ql0, pe0, 0);
                            ql1 = v_f32_mov_vb(v_f32_shuffle_b(x0, s1_dir, 0, q4_undef_f32()), 0, ql1, pe0, 0);
                            ql2 = v_f32_mov_vb(v_f32_shuffle_b(x0, s2_dir, 0, q4_undef_f32()), 0, ql2, pe0, 0);
                            qh0 = v_f32_mov_vb(v_f32_shuffle_b(y0, s0_dir, 0, q4_undef_f32()), 0, qh0, pe0, 0);
                            qh1 = v_f32_mov_vb(v_f32_shuffle_b(y0, s1_dir, 0, q4_undef_f32()), 0, qh1, pe0, 0);
                            qh2 = v_f32_mov_vb(v_f32_shuffle_b(y0, s2_dir, 0, q4_undef_f32()), 0, qh2, pe0, 0);
                            ql0 = v_f32_mov_vb(v_f32_shuffle_b(x1, s0_dir, 0, q4_undef_f32()), 0, ql0, pe1, 0);
                            ql1 = v_f32_mov_vb(v_f32_shuffle_b(x1, s1_dir, 0, q4_undef_f32()), 0, ql1, pe1, 0);
                            ql2 = v_f32_mov_vb(v_f32_shuffle_b(x1, s2_dir, 0, q4_undef_f32()), 0, ql2, pe1, 0);
                            qh0 = v_f32_mov_vb(v_f32_shuffle_b(y1, s0_dir, 0, q4_undef_f32()), 0, qh0, pe1, 0);
                            qh1 = v_f32_mov_vb(v_f32_shuffle_b(y1, s1_dir, 0, q4_undef_f32()), 0, qh1, pe1, 0);
                            qh2 = v_f32_mov_vb(v_f32_shuffle_b(y1, s2_dir, 0, q4_undef_f32()), 0, qh2, pe1, 0);
                        }
                    } else {
#pragma nounroll
                        for (int dt = 0; dt < 16; dt += 2) {
                            const bfloat128 bx0 = v_bf16_ld_tnsr_b(c_lo, in0); c_lo[1] += 1;
                            const bfloat128 bx1 = v_bf16_ld_tnsr_b(c_lo, in0); c_lo[1] += 1;
                            const bfloat128 by0 = v_bf16_ld_tnsr_b(c_hi, in0); c_hi[1] += 1;
                            const bfloat128 by1 = v_bf16_ld_tnsr_b(c_hi, in0); c_hi[1] += 1;
                            const float64 x0 = convert_bfloat128_to_float128(bx0, SW_LINEAR).v1;
                            const float64 x1 = convert_bfloat128_to_float128(bx1, SW_LINEAR).v1;
                            const float64 y0 = convert_bfloat128_to_float128(by0, SW_LINEAR).v1;
                            const float64 y1 = convert_bfloat128_to_float128(by1, SW_LINEAR).v1;
                            const bool64 pe0 = v_i32_cmp_eq_b(i_mod32, dt + 0);
                            const bool64 pe1 = v_i32_cmp_eq_b(i_mod32, dt + 1);
                            ql0 = v_f32_mov_vb(v_f32_shuffle_b(x0, s0_dir, 0, q4_undef_f32()), 0, ql0, pe0, 0);
                            ql1 = v_f32_mov_vb(v_f32_shuffle_b(x0, s1_dir, 0, q4_undef_f32()), 0, ql1, pe0, 0);
                            ql2 = v_f32_mov_vb(v_f32_shuffle_b(x0, s2_dir, 0, q4_undef_f32()), 0, ql2, pe0, 0);
                            qh0 = v_f32_mov_vb(v_f32_shuffle_b(y0, s0_dir, 0, q4_undef_f32()), 0, qh0, pe0, 0);
                            qh1 = v_f32_mov_vb(v_f32_shuffle_b(y0, s1_dir, 0, q4_undef_f32()), 0, qh1, pe0, 0);
                            qh2 = v_f32_mov_vb(v_f32_shuffle_b(y0, s2_dir, 0, q4_undef_f32()), 0, qh2, pe0, 0);
                            ql0 = v_f32_mov_vb(v_f32_shuffle_b(x1, s0_dir, 0, q4_undef_f32()), 0, ql0, pe1, 0);
                            ql1 = v_f32_mov_vb(v_f32_shuffle_b(x1, s1_dir, 0, q4_undef_f32()), 0, ql1, pe1, 0);
                            ql2 = v_f32_mov_vb(v_f32_shuffle_b(x1, s2_dir, 0, q4_undef_f32()), 0, ql2, pe1, 0);
                            qh0 = v_f32_mov_vb(v_f32_shuffle_b(y1, s0_dir, 0, q4_undef_f32()), 0, qh0, pe1, 0);
                            qh1 = v_f32_mov_vb(v_f32_shuffle_b(y1, s1_dir, 0, q4_undef_f32()), 0, qh1, pe1, 0);
                            qh2 = v_f32_mov_vb(v_f32_shuffle_b(y1, s2_dir, 0, q4_undef_f32()), 0, qh2, pe1, 0);
                        }
                    }
                    // Shift-insert into DG3 (replaces 4-way if/else q==0..3 -> 4x smaller .text!)
                    // Wait: DG0 gets q=0, DG1 gets q=1, DG2 gets q=2, DG3 gets q=3 -> shift left by 1 DG each iter!
                    a0_0 = v_f32_mov_dual_group_all_b(a0_0, DM_ALL_MASK, 1,2,3,0, MkWrA(3,3,3,0), a0_0);
                    a0_0 = v_f32_mov_dual_group_all_b(ql0,  DM_ALL_MASK, 0,0,0,0, MkWrA(0,0,0,3), a0_0);
                    b0_0 = v_f32_mov_dual_group_all_b(b0_0, DM_ALL_MASK, 1,2,3,0, MkWrA(3,3,3,0), b0_0);
                    b0_0 = v_f32_mov_dual_group_all_b(ql0,  DM_ALL_MASK, 0,0,0,2, MkWrA(0,0,0,3), b0_0);
                    a1_0 = v_f32_mov_dual_group_all_b(a1_0, DM_ALL_MASK, 1,2,3,0, MkWrA(3,3,3,0), a1_0);
                    a1_0 = v_f32_mov_dual_group_all_b(qh0,  DM_ALL_MASK, 0,0,0,0, MkWrA(0,0,0,3), a1_0);
                    b1_0 = v_f32_mov_dual_group_all_b(b1_0, DM_ALL_MASK, 1,2,3,0, MkWrA(3,3,3,0), b1_0);
                    b1_0 = v_f32_mov_dual_group_all_b(qh0,  DM_ALL_MASK, 0,0,0,2, MkWrA(0,0,0,3), b1_0);

                    a0_1 = v_f32_mov_dual_group_all_b(a0_1, DM_ALL_MASK, 1,2,3,0, MkWrA(3,3,3,0), a0_1);
                    a0_1 = v_f32_mov_dual_group_all_b(ql1,  DM_ALL_MASK, 0,0,0,0, MkWrA(0,0,0,3), a0_1);
                    b0_1 = v_f32_mov_dual_group_all_b(b0_1, DM_ALL_MASK, 1,2,3,0, MkWrA(3,3,3,0), b0_1);
                    b0_1 = v_f32_mov_dual_group_all_b(ql1,  DM_ALL_MASK, 0,0,0,2, MkWrA(0,0,0,3), b0_1);
                    a1_1 = v_f32_mov_dual_group_all_b(a1_1, DM_ALL_MASK, 1,2,3,0, MkWrA(3,3,3,0), a1_1);
                    a1_1 = v_f32_mov_dual_group_all_b(qh1,  DM_ALL_MASK, 0,0,0,0, MkWrA(0,0,0,3), a1_1);
                    b1_1 = v_f32_mov_dual_group_all_b(b1_1, DM_ALL_MASK, 1,2,3,0, MkWrA(3,3,3,0), b1_1);
                    b1_1 = v_f32_mov_dual_group_all_b(qh1,  DM_ALL_MASK, 0,0,0,2, MkWrA(0,0,0,3), b1_1);

                    a0_2 = v_f32_mov_dual_group_all_b(a0_2, DM_ALL_MASK, 1,2,3,0, MkWrA(3,3,3,0), a0_2);
                    a0_2 = v_f32_mov_dual_group_all_b(ql2,  DM_ALL_MASK, 0,0,0,0, MkWrA(0,0,0,3), a0_2);
                    b0_2 = v_f32_mov_dual_group_all_b(b0_2, DM_ALL_MASK, 1,2,3,0, MkWrA(3,3,3,0), b0_2);
                    b0_2 = v_f32_mov_dual_group_all_b(ql2,  DM_ALL_MASK, 0,0,0,2, MkWrA(0,0,0,3), b0_2);
                    a1_2 = v_f32_mov_dual_group_all_b(a1_2, DM_ALL_MASK, 1,2,3,0, MkWrA(3,3,3,0), a1_2);
                    a1_2 = v_f32_mov_dual_group_all_b(qh2,  DM_ALL_MASK, 0,0,0,0, MkWrA(0,0,0,3), a1_2);
                    b1_2 = v_f32_mov_dual_group_all_b(b1_2, DM_ALL_MASK, 1,2,3,0, MkWrA(3,3,3,0), b1_2);
                    b1_2 = v_f32_mov_dual_group_all_b(qh2,  DM_ALL_MASK, 0,0,0,2, MkWrA(0,0,0,3), b1_2);
                }
                v3_ab_vlm[0  + (hlf << 1) + 0] = a0_0; v3_ab_vlm[0  + (hlf << 1) + 1] = a1_0;
                v3_ab_vlm[4  + (hlf << 1) + 0] = b0_0; v3_ab_vlm[4  + (hlf << 1) + 1] = b1_0;
                v3_ab_vlm[8  + (hlf << 1) + 0] = a0_1; v3_ab_vlm[8  + (hlf << 1) + 1] = a1_1;
                v3_ab_vlm[12 + (hlf << 1) + 0] = b0_1; v3_ab_vlm[12 + (hlf << 1) + 1] = b1_1;
                v3_ab_vlm[16 + (hlf << 1) + 0] = a0_2; v3_ab_vlm[16 + (hlf << 1) + 1] = a1_2;
                v3_ab_vlm[20 + (hlf << 1) + 0] = b0_2; v3_ab_vlm[20 + (hlf << 1) + 1] = b1_2;
            }

            // Phase 2: Compact 2-half compute + emit for each of the M heads (<= 16 KiB total .text!)
#pragma nounroll
            for (int m = 0; m < M; ++m) {
                const int h = h0 + m;
                const int vb = m << 3;
                const float64 negA = v_f32_shuffle_b(v3_rep_dg(v_f32_ld_tnsr_b((int5){h, 0, 0, 0, 0}, in1), 0), s0_dir, 0, q4_undef_f32());
                const float64 dtb  = v_f32_shuffle_b(v3_rep_dg(v_f32_ld_tnsr_b((int5){h, 0, 0, 0, 0}, in2), 0), s0_dir, 0, q4_undef_f32());
                float64 g127 = 0.0f;
                float64 g_max_v = -1e9f;
                float64 meta_d16 = 0.0f;
                const int64 i_mod16 = i_lanes & 15;
                float128 gv23 = {0.0f, 0.0f}, bv23 = {0.0f, 0.0f};
#pragma nounroll
                for (int hlf = 0; hlf < n_hlf; ++hlf) {
                    const float64 a0 = v3_ab_vlm[vb + (hlf << 1) + 0], a1 = v3_ab_vlm[vb + (hlf << 1) + 1];
                    const float64 b0 = v3_ab_vlm[vb + 4 + (hlf << 1) + 0], b1 = v3_ab_vlm[vb + 4 + (hlf << 1) + 1];
                    float128 bv, sp;
                    V3_SIG_SP_INTERLEAVED(((float128){b0, b1}), v_f32_add_x2_b((float128){a0, a1}, dtb, dtb), bv, sp);
                    float128 gv = v_f32_mul_x2_b(sp, negA, negA);
                    g_max_v = v_f32_max_b(g_max_v, v_f32_max_b(gv.v1, gv.v2));
                    // Per-16-token diag16 flag: max(g[t] in DG d) < -13 -> meta lane ((d)<<4) | (4 + 2*hlf + {0,1})!
                    float64 m1 = v_f32_max_b(gv.v1, v_f32_mov_group_b(gv.v1, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32()));
                    float64 m2 = v_f32_max_b(gv.v2, v_f32_mov_group_b(gv.v2, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32()));
                    m1 = v_f32_max_b(m1, v_f32_shuffle_b(m1, mx4, 0, q4_undef_f32()));
                    m2 = v_f32_max_b(m2, v_f32_shuffle_b(m2, mx4, 0, q4_undef_f32()));
                    m1 = v_f32_max_b(m1, v_f32_shuffle_b(m1, mx2, 0, q4_undef_f32()));
                    m2 = v_f32_max_b(m2, v_f32_shuffle_b(m2, mx2, 0, q4_undef_f32()));
                    m1 = v_f32_max_b(m1, v_f32_shuffle_b(m1, mx1, 0, q4_undef_f32()));
                    m2 = v_f32_max_b(m2, v_f32_shuffle_b(m2, mx1, 0, q4_undef_f32()));
                    const float64 d1 = v_f32_sel_less_f32_b(m1, (float64)-13.0f, (float64)1.0f, (float64)0.0f);
                    const float64 d2 = v_f32_sel_less_f32_b(m2, (float64)-13.0f, (float64)1.0f, (float64)0.0f);
                    meta_d16 = v_f32_sel_eq_i32_b(i_mod16, 4 + (hlf << 1), d1, meta_d16);
                    meta_d16 = v_f32_sel_eq_i32_b(i_mod16, 5 + (hlf << 1), d2, meta_d16);
                    V3_PREFIX_SUM64_2(gv.v1, gv.v2, ms1, ms2, ms4, p1, p2, p4, p_hi8, p16, p32, p48);
                    if (hlf == 0) {
                        gv.v2 += v3_bcast_lane64(gv.v1, 63);
                        g127 = v3_bcast_lane64(gv.v2, 63);
                        v3_ab_vlm[vb + 0] = gv.v1; v3_ab_vlm[vb + 1] = gv.v2;
                        v3_ab_vlm[vb + 4] = bv.v1; v3_ab_vlm[vb + 5] = bv.v2;
                    } else {
                        gv.v1 += g127;
                        gv.v2 += v3_bcast_lane64(gv.v1, 63);
                        gv23 = gv; bv23 = bv;
                    }
                }
                const float64 g_end = Q4_GDNV3_C128 ? g127 : v3_bcast_lane64(gv23.v2, 63);
                const float64 g_mid = g_end * 0.5f;
                float64 decay_end = 0.0f;
#pragma nounroll
                for (int hlf = 0; hlf < n_hlf; ++hlf) {
                    const float128 gv = (hlf == 0) ? (float128){v3_ab_vlm[vb + 0], v3_ab_vlm[vb + 1]} : gv23;
                    const float128 bv = (hlf == 0) ? (float128){v3_ab_vlm[vb + 4], v3_ab_vlm[vb + 5]} : bv23;
                    const int t0 = hlf << 7;
                    v_f32_st_tnsr((int5){t0,      h, ch, 0, 0}, out0, gv.v1);
                    v_f32_st_tnsr((int5){t0 + 64, h, ch, 0, 0}, out0, gv.v2);
                    v_f32_st_tnsr((int5){t0,      h, ch, 1, 0}, out0, bv.v1);
                    v_f32_st_tnsr((int5){t0 + 64, h, ch, 1, 0}, out0, bv.v2);
                    const float128 eg = v3_exp_neg_x2(gv);
                    if (hlf == (n_hlf - 1)) decay_end = v3_bcast_lane64(eg.v2, 63);
                    v_f32_st_tnsr((int5){t0,      h, ch, 2, 0}, out0, bv.v1 * eg.v1);
                    v_f32_st_tnsr((int5){t0 + 64, h, ch, 2, 0}, out0, bv.v2 * eg.v2);
                    v_f32_st_tnsr((int5){t0,      h, ch, 3, 0}, out0, eg.v1);
                    v_f32_st_tnsr((int5){t0 + 64, h, ch, 3, 0}, out0, eg.v2);
                    const float128 ed = v3_exp_neg_x2((float128){g_end - gv.v1, g_end - gv.v2});
                    v_f32_st_tnsr((int5){t0,      h, ch, 4, 0}, out0, ed.v1);
                    v_f32_st_tnsr((int5){t0 + 64, h, ch, 4, 0}, out0, ed.v2);
                    const float128 up = v3_exp_any_x2((float128){gv.v1 - g_mid, gv.v2 - g_mid});
                    v_f32_st_tnsr((int5){t0,      h, ch, 5, 0}, out0, up.v1);
                    v_f32_st_tnsr((int5){t0 + 64, h, ch, 5, 0}, out0, up.v2);
                    v_f32_st_tnsr((int5){t0,      h, ch, 7, 0}, out0, (-bv.v1) * up.v1);
                    v_f32_st_tnsr((int5){t0 + 64, h, ch, 7, 0}, out0, (-bv.v2) * up.v2);
                    const float128 un = v3_exp_any_x2((float128){g_mid - gv.v1, g_mid - gv.v2});
                    v_f32_st_tnsr((int5){t0,      h, ch, 6, 0}, out0, un.v1);
                    v_f32_st_tnsr((int5){t0 + 64, h, ch, 6, 0}, out0, un.v2);
                }
                g_max_v = v_f32_max_b(g_max_v, v_f32_mov_group_b(g_max_v, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32()));
                g_max_v = v_f32_max_b(g_max_v, v_f32_mov_dual_group_all_b(g_max_v, DM_ALL_MASK, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), q4_undef_f32()));
                g_max_v = v_f32_max_b(g_max_v, v_f32_mov_dual_group_all_b(g_max_v, DM_ALL_MASK, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), q4_undef_f32()));
                g_max_v = v_f32_max_b(g_max_v, v_f32_shuffle_b(g_max_v, mx4, 0, q4_undef_f32()));
                g_max_v = v_f32_max_b(g_max_v, v_f32_shuffle_b(g_max_v, mx2, 0, q4_undef_f32()));
                g_max_v = v_f32_max_b(g_max_v, v_f32_shuffle_b(g_max_v, mx1, 0, q4_undef_f32()));
                const float64 span_ok   = v_f32_sel_geq_f32_b(g_end,   (float64)-150.0f, (float64)1.0f, (float64)0.0f);
                const float64 diag_only = v_f32_sel_less_f32_b(g_max_v, (float64)-13.0f,  (float64)1.0f, (float64)0.0f);
                float64 meta = v_f32_sel_eq_i32_b(i_lanes, 0, decay_end, meta_d16);
                meta = v_f32_sel_eq_i32_b(i_lanes, 1, span_ok, meta);
                meta = v_f32_sel_eq_i32_b(i_lanes, 2, diag_only, meta);
                v_f32_st_tnsr((int5){0, h, ch, 0, 0}, out1, meta);
            }
            item += M;
        }
        return;
    }
#endif

// =====================================================================================================
// MODE 0: `conv_l2_v3` — 1-op Conv1d (`SW_L0CS`) + 8-Op VRF-Shuffle SiLU + Exact L2 + Zero-VMOV Emit!
// =====================================================================================================
#if (Q4_GDNV3_MODE_MASK & 0x01)
    if (mode == 0) {
        const int has_bias    = flags & 32;
        const int is_reset    = flags & 256;
        const int fused_vbkbe = flags & 512;
        const int batched_seq = Q4_GDNV3_C128 ? ((flags >> 11) & 1) : 0;
        const int apply_fp8   = (flags >> 12) & 1;
        const int N = (param_n > 0) ? param_n : (get_dim_size(in0, 1) >> (Q4_GDNV3_C128 ? 7 : 8));
        const int last_sc = Q4_GDNV3_C128 ? ((N << 1) - 1) : ((N << 2) - 1);
        const float64 q_scale_v = 0.08838834764831845f;
        const float64 z0 = 0.0f;
        const bfloat128 zb = (bfloat128)0.0bf;
        bfloat128 sig_c0, sig_c1;
        Q4_BF16_SIG_INIT(sig_c0, sig_c1);
        const bfloat128 k256 = (bfloat128)(bf16)256.0f;

        const uint64 l8 = u_lanes & 7u;
        const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 m4 = *((const uchar256*)&c4_u);
        const uchar256 m2 = *((const uchar256*)&c2_u);
        const uchar256 m1 = *((const uchar256*)&c1_u);

        for (int item = start[1]; item < end[1]; ++item) {
            // Contiguous row-streaming (`sc` outer, `tile` inner) + exact `K, V0, Q, V1` workload balance!
            const int tile = item & 63;
            const int sc   = item >> 6;
            const int ch   = Q4_GDNV3_C128 ? (sc >> 1) : (sc >> 2);
            const int q4   = Q4_GDNV3_C128 ? (sc & 1)  : (sc & 3);
            const int t_base   = q4 << 6;        // 0, 64 (C=128) or 0, 64, 128, 192 (C=256)
            const int row_base = (Q4_GDNV3_C128 ? (ch << 7) : (ch << 8)) + t_base;

            const int rem = tile & 3;
            int kind, idx;
            if (rem == 0)      { kind = 0; idx = tile >> 2; }                      // K: 0..15
            else if (rem == 2) { kind = 1; idx = tile >> 2; }                      // Q: 0..15
            else               { kind = 2; idx = ((tile >> 2) << 1) | (rem >> 1); } // V: 0..31 (rem=1->2g, rem=3->2g+1)

            const int col = (kind == 1) ? (idx << 7)
                          : (kind == 0) ? (2048 + (idx << 7))
                                        : (4096 + (idx << 7));

            v3_bw_vlm[0] = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, in1);
            v3_bw_vlm[1] = v_bf16_ld_tnsr_b((int5){col, 1, 0, 0, 0}, in1);
            v3_bw_vlm[2] = v_bf16_ld_tnsr_b((int5){col, 2, 0, 0, 0}, in1);
            v3_bw_vlm[3] = v_bf16_ld_tnsr_b((int5){col, 3, 0, 0, 0}, in1);
            if (has_bias) {
                const bfloat128 b_bf = convert_float128_to_bfloat128((float128){v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, in4), v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, in4)}, SW_LINEAR);
                const float128 b_eo = v_convert_bf16_to_f32_all_b(b_bf);
                v3_bias_vlm[0] = b_eo.v1;
                v3_bias_vlm[1] = b_eo.v2;
            } else {
                v3_bias_vlm[0] = z0;
                v3_bias_vlm[1] = z0;
            }

            const int use_in0_hist = batched_seq ? (q4 > 0) : (row_base > 0);
            const int hist_s       = batched_seq ? ch : 0;
            if (use_in0_hist) {
                v3_bw_vlm[4] = v_bf16_ld_tnsr_b((int5){col, row_base - 3, 0, 0, 0}, in0, SW_L0CS);
                v3_bw_vlm[5] = v_bf16_ld_tnsr_b((int5){col, row_base - 2, 0, 0, 0}, in0, SW_L0CS);
                v3_bw_vlm[6] = v_bf16_ld_tnsr_b((int5){col, row_base - 1, 0, 0, 0}, in0, SW_L0CS);
            } else if (!is_reset) {
                v3_bw_vlm[4] = v_bf16_ld_tnsr_b((int5){col, 0, hist_s, 0, 0}, in2, SW_L0CS);
                v3_bw_vlm[5] = v_bf16_ld_tnsr_b((int5){col, 1, hist_s, 0, 0}, in2, SW_L0CS);
                v3_bw_vlm[6] = v_bf16_ld_tnsr_b((int5){col, 2, hist_s, 0, 0}, in2, SW_L0CS);
            } else {
                v3_bw_vlm[4] = zb;
                v3_bw_vlm[5] = zb;
                v3_bw_vlm[6] = zb;
            }

            if (apply_fp8) {
                const float64 ws_lo = v_f32_ld_tnsr_b((int5){col,      0, 0, 0, 0}, in6);
                const float64 ws_hi = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, in6);
                const bfloat128 ws_bf = v_convert_f32_to_bf16_all_b((float128){ws_lo, ws_hi});
                v3_bw_vlm[7] = ws_bf;
                v3_bw_vlm[0] = v_bf16_mul_b(v3_bw_vlm[0], ws_bf);
                v3_bw_vlm[1] = v_bf16_mul_b(v3_bw_vlm[1], ws_bf);
                v3_bw_vlm[2] = v_bf16_mul_b(v3_bw_vlm[2], ws_bf);
                v3_bw_vlm[3] = v_bf16_mul_b(v3_bw_vlm[3], ws_bf);
                const float64 xs_f = v_f32_ld_tnsr_b((int5){row_base, 0, 0, 0, 0}, in5);
                v3_xs_vlm[0] = v_convert_f32_to_bf16_all_b((float128){xs_f, xs_f});
                if (use_in0_hist) {
                    const float64 xsp = v_f32_ld_tnsr_b((int5){row_base - 64, 0, 0, 0, 0}, in5);
                    const bfloat128 xgp = v3_bf16_bcast64_8(v_convert_f32_to_bf16_all_b((float128){xsp, xsp}), 3, 1);
                    v3_bw_vlm[4] = v_bf16_mul_b(v3_bw_vlm[4], v_bf16_shuffle_b(xgp, (uchar256)0x8au, 0, q4_undef_bf16()));
                    v3_bw_vlm[5] = v_bf16_mul_b(v3_bw_vlm[5], v_bf16_shuffle_b(xgp, (uchar256)0x8cu, 0, q4_undef_bf16()));
                    v3_bw_vlm[6] = v_bf16_mul_b(v3_bw_vlm[6], v_bf16_shuffle_b(xgp, (uchar256)0x8eu, 0, q4_undef_bf16()));
                } else if (!is_reset) {
                    const bfloat128 inv_ws = v_convert_f32_to_bf16_all_b((float128){dm_rcp(ws_lo), dm_rcp(ws_hi)});
                    v3_bw_vlm[4] = v_bf16_mul_b(v3_bw_vlm[4], inv_ws);
                    v3_bw_vlm[5] = v_bf16_mul_b(v3_bw_vlm[5], inv_ws);
                    v3_bw_vlm[6] = v_bf16_mul_b(v3_bw_vlm[6], inv_ws);
                }
            } else {
                v3_bw_vlm[7] = (bfloat128)(bf16)1.0f;
                v3_xs_vlm[0] = (bfloat128)(bf16)1.0f;
            }

            // ZERO-PACK 1-cycle conversion of 64 FP32 scalars (`v_convert_f32_to_bf16_all_b({f, f})`)!
            const int h0 = idx << 1;
            bfloat128 sc0_bf = zb, sc1_bf = zb, sc2_bf = zb, sc3_bf = zb;
            if (kind == 2) {
                const float64 f0 = v_f32_ld_tnsr_b((int5){t_base, idx, ch, 1, 0}, in3);
                sc0_bf = v_convert_f32_to_bf16_all_b((float128){f0, f0});
            } else if (kind == 1) {
                const float64 f0 = v_f32_ld_tnsr_b((int5){t_base, h0,     ch, 3, 0}, in3);
                const float64 f1 = v_f32_ld_tnsr_b((int5){t_base, h0 + 1, ch, 3, 0}, in3);
                sc0_bf = v_convert_f32_to_bf16_all_b((float128){f0, f0});
                sc1_bf = v_convert_f32_to_bf16_all_b((float128){f1, f1});
            } else {
                const float64 f0 = v_f32_ld_tnsr_b((int5){t_base, h0,     ch, 2, 0}, in3);
                const float64 f1 = v_f32_ld_tnsr_b((int5){t_base, h0 + 1, ch, 2, 0}, in3);
                const float64 f2 = v_f32_ld_tnsr_b((int5){t_base, h0,     ch, 4, 0}, in3);
                const float64 f3 = v_f32_ld_tnsr_b((int5){t_base, h0 + 1, ch, 4, 0}, in3);
                sc0_bf = v_convert_f32_to_bf16_all_b((float128){f0, f0});
                sc1_bf = v_convert_f32_to_bf16_all_b((float128){f1, f1});
                sc2_bf = v_convert_f32_to_bf16_all_b((float128){f2, f2});
                sc3_bf = v_convert_f32_to_bf16_all_b((float128){f3, f3});
            }

            int5 cin  = {col, row_base, 0, 0, 0};
            int5 cq0  = {0, t_base, idx,    ch, 0};
            int5 ch00 = {0, t_base, h0,     ch, 0};
            int5 ch10 = {0, t_base, h0 + 1, ch, 0};
            int5 ck00 = {fused_vbkbe ? 128 : 0, t_base, h0,     ch, 0};
            int5 ck10 = {fused_vbkbe ? 128 : 0, t_base, h0 + 1, ch, 0};

            if (kind == 2) {
                // V (50% of all items!): 1-PASS FUSED Conv1d + 6-Op SIG6 + beta -> out2 (8-tok outer bg, 4-tok inner -> 0 VRF spills!)
                const bfloat128 w0 = v3_bw_vlm[0], w1 = v3_bw_vlm[1], w2 = v3_bw_vlm[2], w3 = v3_bw_vlm[3];
                const float128 bv  = {v3_bias_vlm[0], v3_bias_vlm[1]};
                bfloat128 f0 = v3_bw_vlm[4], f1 = v3_bw_vlm[5], f2 = v3_bw_vlm[6];
                bfloat128 x0 = v_bf16_ld_tnsr_b(cin, in0, SW_L0CS); cin[1] += 1;
                bfloat128 x1 = v_bf16_ld_tnsr_b(cin, in0, SW_L0CS); cin[1] += 1;
                bfloat128 x2 = v_bf16_ld_tnsr_b(cin, in0, SW_L0CS); cin[1] += 1;
                bfloat128 x3 = v_bf16_ld_tnsr_b(cin, in0, SW_L0CS); cin[1] += 1;
#pragma nounroll
                for (int g8 = 0; g8 < 8; ++g8) {
                    const bfloat128 bg = v3_bf16_bcast64_8(sc0_bf, g8 >> 1, g8 & 1);
                    const bfloat128 xg = v3_bf16_bcast64_8(v3_xs_vlm[0], g8 >> 1, g8 & 1);
#pragma nounroll
                    for (int h2 = 0; h2 < 2; ++h2) {
                        const unsigned char bm = h2 ? 0x88u : 0x80u;
                        const bfloat128 sx0_ = v_bf16_mul_b(x0, v_bf16_shuffle_b(xg, (uchar256)(unsigned char)(bm + 0u), 0, q4_undef_bf16()));
                        const bfloat128 sx1_ = v_bf16_mul_b(x1, v_bf16_shuffle_b(xg, (uchar256)(unsigned char)(bm + 2u), 0, q4_undef_bf16()));
                        const bfloat128 sx2_ = v_bf16_mul_b(x2, v_bf16_shuffle_b(xg, (uchar256)(unsigned char)(bm + 4u), 0, q4_undef_bf16()));
                        const bfloat128 sx3_ = v_bf16_mul_b(x3, v_bf16_shuffle_b(xg, (uchar256)(unsigned char)(bm + 6u), 0, q4_undef_bf16()));
                        float128 a0_ = v_bf16_madd_acc32_b(f0,   w0, bv, 0);
                        float128 a1_ = v_bf16_madd_acc32_b(f1,   w0, bv, 0);
                        float128 a2_ = v_bf16_madd_acc32_b(f2,   w0, bv, 0);
                        float128 a3_ = v_bf16_madd_acc32_b(sx0_, w0, bv, 0);
                        a0_ = v_bf16_mac_acc32_b(f1,   w1, a0_, 0);
                        a1_ = v_bf16_mac_acc32_b(f2,   w1, a1_, 0);
                        a2_ = v_bf16_mac_acc32_b(sx0_, w1, a2_, 0);
                        a3_ = v_bf16_mac_acc32_b(sx1_, w1, a3_, 0);
                        a0_ = v_bf16_mac_acc32_b(f2,   w2, a0_, 0);
                        a1_ = v_bf16_mac_acc32_b(sx0_, w2, a1_, 0);
                        a2_ = v_bf16_mac_acc32_b(sx1_, w2, a2_, 0);
                        a3_ = v_bf16_mac_acc32_b(sx2_, w2, a3_, 0);
                        a0_ = v_bf16_mac_acc32_b(sx0_, w3, a0_, 0);
                        a1_ = v_bf16_mac_acc32_b(sx1_, w3, a1_, 0);
                        a2_ = v_bf16_mac_acc32_b(sx2_, w3, a2_, 0);
                        a3_ = v_bf16_mac_acc32_b(sx3_, w3, a3_, 0);
                        f0 = sx1_; f1 = sx2_; f2 = sx3_;
                        const int do_pre = (g8 < 7 || h2 == 0);
                        x0 = v_bf16_ld_tnsr_b(cin, in0, SW_L0CS, x0, do_pre, 0); cin[1] += do_pre;
                        x1 = v_bf16_ld_tnsr_b(cin, in0, SW_L0CS, x1, do_pre, 0); cin[1] += do_pre;
                        x2 = v_bf16_ld_tnsr_b(cin, in0, SW_L0CS, x2, do_pre, 0); cin[1] += do_pre;
                        x3 = v_bf16_ld_tnsr_b(cin, in0, SW_L0CS, x3, do_pre, 0); cin[1] += do_pre;
                        const bfloat128 y0_ = v_convert_f32_to_bf16_all_b(a0_);
                        const bfloat128 y1_ = v_convert_f32_to_bf16_all_b(a1_);
                        const bfloat128 y2_ = v_convert_f32_to_bf16_all_b(a2_);
                        const bfloat128 y3_ = v_convert_f32_to_bf16_all_b(a3_);
                        bfloat128 sg0_, sg1_, sg2_, sg3_;
                        Q4_BF16_SIG4(y0_, y1_, y2_, y3_, sig_c0, sig_c1, k256, (bf16)0.5f, sg0_, sg1_, sg2_, sg3_);
                        const bfloat128 bt0_ = v_bf16_shuffle_b(bg, (uchar256)(unsigned char)(bm + 0u), 0, q4_undef_bf16());
                        const bfloat128 bt1_ = v_bf16_shuffle_b(bg, (uchar256)(unsigned char)(bm + 2u), 0, q4_undef_bf16());
                        const bfloat128 bt2_ = v_bf16_shuffle_b(bg, (uchar256)(unsigned char)(bm + 4u), 0, q4_undef_bf16());
                        const bfloat128 bt3_ = v_bf16_shuffle_b(bg, (uchar256)(unsigned char)(bm + 6u), 0, q4_undef_bf16());
                        const bfloat128 xb0_ = v_bf16_mul_b(y0_, bt0_), xb1_ = v_bf16_mul_b(y1_, bt1_);
                        const bfloat128 xb2_ = v_bf16_mul_b(y2_, bt2_), xb3_ = v_bf16_mul_b(y3_, bt3_);
                        v_bf16_st_tnsr(cq0, out2, v_bf16_mul_b(xb0_, sg0_)); cq0[1] += 1;
                        v_bf16_st_tnsr(cq0, out2, v_bf16_mul_b(xb1_, sg1_)); cq0[1] += 1;
                        v_bf16_st_tnsr(cq0, out2, v_bf16_mul_b(xb2_, sg2_)); cq0[1] += 1;
                        v_bf16_st_tnsr(cq0, out2, v_bf16_mul_b(xb3_, sg3_)); cq0[1] += 1;
                    }
                }
                if (batched_seq ? (q4 == 1) : (sc == last_sc)) {
                    const bfloat128 ws_o = v3_bw_vlm[7];
                    v_bf16_st_tnsr((int5){col, 0, hist_s, 0, 0}, out6, v_bf16_mul_b(f0, ws_o));
                    v_bf16_st_tnsr((int5){col, 1, hist_s, 0, 0}, out6, v_bf16_mul_b(f1, ws_o));
                    v_bf16_st_tnsr((int5){col, 2, hist_s, 0, 0}, out6, v_bf16_mul_b(f2, ws_o));
                }
            } else {
                // Q/K: 1-PASS FUSED Conv1d + 6-Op SIG6 + sq (ZERO y VLM round-trip!) + Exact FP32 L2 + ZERO-PACK Emit!
#pragma nounroll
                for (int b2 = 0; b2 < 2; ++b2) {
                    {
                        const bfloat128 w0 = v3_bw_vlm[0], w1 = v3_bw_vlm[1], w2 = v3_bw_vlm[2], w3 = v3_bw_vlm[3];
                        const float128 bv  = {v3_bias_vlm[0], v3_bias_vlm[1]};
                        bfloat128 f0 = v3_bw_vlm[4], f1 = v3_bw_vlm[5], f2 = v3_bw_vlm[6];
                        bfloat128 x0 = v_bf16_ld_tnsr_b(cin, in0, SW_L0CS); cin[1] += 1;
                        bfloat128 x1 = v_bf16_ld_tnsr_b(cin, in0, SW_L0CS); cin[1] += 1;
                        bfloat128 x2 = v_bf16_ld_tnsr_b(cin, in0, SW_L0CS); cin[1] += 1;
                        bfloat128 x3 = v_bf16_ld_tnsr_b(cin, in0, SW_L0CS); cin[1] += 1;
#define V3_CONV_QK4(Q8_IDX, DO_PRELOAD) do {                                                          \
                            const int q8i_ = (Q8_IDX);                                                \
                            const bfloat128 xg_ = v3_bf16_bcast64_8(v3_xs_vlm[0], (b2 << 1) | (q8i_ >> 2), (q8i_ >> 1) & 1); \
                            const unsigned char xbm_ = (q8i_ & 1) ? 0x88u : 0x80u;                    \
                            const bfloat128 sx0_ = v_bf16_mul_b(x0, v_bf16_shuffle_b(xg_, (uchar256)(unsigned char)(xbm_ + 0u), 0, q4_undef_bf16())); \
                            const bfloat128 sx1_ = v_bf16_mul_b(x1, v_bf16_shuffle_b(xg_, (uchar256)(unsigned char)(xbm_ + 2u), 0, q4_undef_bf16())); \
                            const bfloat128 sx2_ = v_bf16_mul_b(x2, v_bf16_shuffle_b(xg_, (uchar256)(unsigned char)(xbm_ + 4u), 0, q4_undef_bf16())); \
                            const bfloat128 sx3_ = v_bf16_mul_b(x3, v_bf16_shuffle_b(xg_, (uchar256)(unsigned char)(xbm_ + 6u), 0, q4_undef_bf16())); \
                            float128 a0_ = v_bf16_madd_acc32_b(f0,   w0, bv, 0);                      \
                            float128 a1_ = v_bf16_madd_acc32_b(f1,   w0, bv, 0);                      \
                            float128 a2_ = v_bf16_madd_acc32_b(f2,   w0, bv, 0);                      \
                            float128 a3_ = v_bf16_madd_acc32_b(sx0_, w0, bv, 0);                      \
                            a0_ = v_bf16_mac_acc32_b(f1,   w1, a0_, 0);                               \
                            a1_ = v_bf16_mac_acc32_b(f2,   w1, a1_, 0);                               \
                            a2_ = v_bf16_mac_acc32_b(sx0_, w1, a2_, 0);                               \
                            a3_ = v_bf16_mac_acc32_b(sx1_, w1, a3_, 0);                               \
                            a0_ = v_bf16_mac_acc32_b(f2,   w2, a0_, 0);                               \
                            a1_ = v_bf16_mac_acc32_b(sx0_, w2, a1_, 0);                               \
                            a2_ = v_bf16_mac_acc32_b(sx1_, w2, a2_, 0);                               \
                            a3_ = v_bf16_mac_acc32_b(sx2_, w2, a3_, 0);                               \
                            a0_ = v_bf16_mac_acc32_b(sx0_, w3, a0_, 0);                               \
                            a1_ = v_bf16_mac_acc32_b(sx1_, w3, a1_, 0);                               \
                            a2_ = v_bf16_mac_acc32_b(sx2_, w3, a2_, 0);                               \
                            a3_ = v_bf16_mac_acc32_b(sx3_, w3, a3_, 0);                               \
                            f0 = sx1_; f1 = sx2_; f2 = sx3_;                                          \
                            if (DO_PRELOAD) {                                                         \
                                x0 = v_bf16_ld_tnsr_b(cin, in0, SW_L0CS); cin[1] += 1;                \
                                x1 = v_bf16_ld_tnsr_b(cin, in0, SW_L0CS); cin[1] += 1;                \
                                x2 = v_bf16_ld_tnsr_b(cin, in0, SW_L0CS); cin[1] += 1;                \
                                x3 = v_bf16_ld_tnsr_b(cin, in0, SW_L0CS); cin[1] += 1;                \
                            }                                                                         \
                            const bfloat128 y0_ = v_convert_f32_to_bf16_all_b(a0_);                   \
                            const bfloat128 y1_ = v_convert_f32_to_bf16_all_b(a1_);                   \
                            const bfloat128 y2_ = v_convert_f32_to_bf16_all_b(a2_);                   \
                            const bfloat128 y3_ = v_convert_f32_to_bf16_all_b(a3_);                   \
                            bfloat128 sg0_, sg1_, sg2_, sg3_;                                         \
                            Q4_BF16_SIG4(y0_, y1_, y2_, y3_, sig_c0, sig_c1, k256, (bf16)0.5f, sg0_, sg1_, sg2_, sg3_); \
                            const bfloat128 s0_ = v_bf16_mul_b(y0_, sg0_);                            \
                            const bfloat128 s1_ = v_bf16_mul_b(y1_, sg1_);                            \
                            const bfloat128 s2_ = v_bf16_mul_b(y2_, sg2_);                            \
                            const bfloat128 s3_ = v_bf16_mul_b(y3_, sg3_);                            \
                            const int vb_ = (q8i_ << 2);                                              \
                            v3_bf_vlm[vb_ + 0] = s0_; v3_bf_vlm[vb_ + 1] = s1_;                       \
                            v3_bf_vlm[vb_ + 2] = s2_; v3_bf_vlm[vb_ + 3] = s3_;                       \
                            const float128 p0_ = v_bf16_mul_acc32_b(s0_, s0_, 0);                     \
                            const float128 p1_ = v_bf16_mul_acc32_b(s1_, s1_, 0);                     \
                            const float128 p2_ = v_bf16_mul_acc32_b(s2_, s2_, 0);                     \
                            const float128 p3_ = v_bf16_mul_acc32_b(s3_, s3_, 0);                     \
                            v3_sq_vlm[vb_ + 0] = p0_.v1 + p0_.v2;                                     \
                            v3_sq_vlm[vb_ + 1] = p1_.v1 + p1_.v2;                                     \
                            v3_sq_vlm[vb_ + 2] = p2_.v1 + p2_.v2;                                     \
                            v3_sq_vlm[vb_ + 3] = p3_.v1 + p3_.v2;                                     \
                        } while (0)
#pragma nounroll
                        for (int q8 = 0; q8 < 7; ++q8) {
                            V3_CONV_QK4(q8, 1);
                        }
                        V3_CONV_QK4(7, 0);
#undef V3_CONV_QK4
                        v3_bw_vlm[4] = f0; v3_bw_vlm[5] = f1; v3_bw_vlm[6] = f2;
                    }
                    float64 q0, q1, q2, q3, q4v, q5, q6, q7;
                    V3_PACK16_TO_4(v3_sq_vlm, 0,  q0,  q1, q2, q3);
                    V3_PACK16_TO_4(v3_sq_vlm, 16, q4v, q5, q6, q7);
                    float128 ra, rb, rc, rd;
                    V3_REDUCE_RSQRT_32TOK(((float128){q0, q1}), ((float128){q2, q3}),
                                          ((float128){q4v, q5}), ((float128){q6, q7}),
                                          (float64)1.0f, l2_eps, m4, m2, m1, ra, rb, rc, rd);
                    if (kind == 1) {
                        ra = v_f32_mul_x2_b(ra, q_scale_v, q_scale_v);
                        rb = v_f32_mul_x2_b(rb, q_scale_v, q_scale_v);
                        rc = v_f32_mul_x2_b(rc, q_scale_v, q_scale_v);
                        rd = v_f32_mul_x2_b(rd, q_scale_v, q_scale_v);
                    }
                    // ZERO-PACK 1-cycle conversion of 32 rsqrt scales!
                    v3_rk_vlm[0] = v_convert_f32_to_bf16_all_b(ra);
                    v3_rk_vlm[1] = v_convert_f32_to_bf16_all_b(rb);
                    v3_rk_vlm[2] = v_convert_f32_to_bf16_all_b(rc);
                    v3_rk_vlm[3] = v_convert_f32_to_bf16_all_b(rd);

#define V3_Q_EMIT4(RP_BF, IS_HI, VB, L0) do {                                                         \
                        bfloat128 rk0_, rk1_, rk2_, rk3_;                                             \
                        V3_GET_RK4((RP_BF), (IS_HI), rk0_, rk1_, rk2_, rk3_);                         \
                        const bfloat128 a0_ = v_bf16_shuffle_b(g0, (uchar256)(0x80u | ((L0) + 0)), 0, q4_undef_bf16()); \
                        const bfloat128 a1_ = v_bf16_shuffle_b(g0, (uchar256)(0x80u | ((L0) + 2)), 0, q4_undef_bf16()); \
                        const bfloat128 a2_ = v_bf16_shuffle_b(g0, (uchar256)(0x80u | ((L0) + 4)), 0, q4_undef_bf16()); \
                        const bfloat128 a3_ = v_bf16_shuffle_b(g0, (uchar256)(0x80u | ((L0) + 6)), 0, q4_undef_bf16()); \
                        const bfloat128 s0_ = v_bf16_mul_b(v3_bf_vlm[(VB) + 0], rk0_);                \
                        const bfloat128 s1_ = v_bf16_mul_b(v3_bf_vlm[(VB) + 1], rk1_);                \
                        const bfloat128 s2_ = v_bf16_mul_b(v3_bf_vlm[(VB) + 2], rk2_);                \
                        const bfloat128 s3_ = v_bf16_mul_b(v3_bf_vlm[(VB) + 3], rk3_);                \
                        const bfloat128 b0_ = v_bf16_shuffle_b(g1, (uchar256)(0x80u | ((L0) + 0)), 0, q4_undef_bf16()); \
                        const bfloat128 b1_ = v_bf16_shuffle_b(g1, (uchar256)(0x80u | ((L0) + 2)), 0, q4_undef_bf16()); \
                        v_bf16_st_tnsr(cq0, out0, s0_); cq0[1] += 1;                                  \
                        v_bf16_st_tnsr(cq0, out0, s1_); cq0[1] += 1;                                  \
                        const bfloat128 b2_ = v_bf16_shuffle_b(g1, (uchar256)(0x80u | ((L0) + 4)), 0, q4_undef_bf16()); \
                        const bfloat128 b3_ = v_bf16_shuffle_b(g1, (uchar256)(0x80u | ((L0) + 6)), 0, q4_undef_bf16()); \
                        v_bf16_st_tnsr(cq0, out0, s2_); cq0[1] += 1;                                  \
                        v_bf16_st_tnsr(cq0, out0, s3_); cq0[1] += 1;                                  \
                        v_bf16_st_tnsr(ch00, out4, v_bf16_mul_b(s0_, a0_)); ch00[1] += 1;             \
                        v_bf16_st_tnsr(ch00, out4, v_bf16_mul_b(s1_, a1_)); ch00[1] += 1;             \
                        v_bf16_st_tnsr(ch00, out4, v_bf16_mul_b(s2_, a2_)); ch00[1] += 1;             \
                        v_bf16_st_tnsr(ch00, out4, v_bf16_mul_b(s3_, a3_)); ch00[1] += 1;             \
                        v_bf16_st_tnsr(ch10, out4, v_bf16_mul_b(s0_, b0_)); ch10[1] += 1;             \
                        v_bf16_st_tnsr(ch10, out4, v_bf16_mul_b(s1_, b1_)); ch10[1] += 1;             \
                        v_bf16_st_tnsr(ch10, out4, v_bf16_mul_b(s2_, b2_)); ch10[1] += 1;             \
                        v_bf16_st_tnsr(ch10, out4, v_bf16_mul_b(s3_, b3_)); ch10[1] += 1;             \
                    } while (0)

#define V3_K_EMIT4(RP_BF, IS_HI, VB, L0) do {                                                         \
                        bfloat128 rk0_, rk1_, rk2_, rk3_;                                             \
                        V3_GET_RK4((RP_BF), (IS_HI), rk0_, rk1_, rk2_, rk3_);                         \
                        const bfloat128 s0_ = v_bf16_mul_b(v3_bf_vlm[(VB) + 0], rk0_);                \
                        const bfloat128 s1_ = v_bf16_mul_b(v3_bf_vlm[(VB) + 1], rk1_);                \
                        const bfloat128 s2_ = v_bf16_mul_b(v3_bf_vlm[(VB) + 2], rk2_);                \
                        const bfloat128 s3_ = v_bf16_mul_b(v3_bf_vlm[(VB) + 3], rk3_);                \
                        v_bf16_st_tnsr(cq0, out1, s0_); cq0[1] += 1;                                  \
                        v_bf16_st_tnsr(cq0, out1, s1_); cq0[1] += 1;                                  \
                        v_bf16_st_tnsr(cq0, out1, s2_); cq0[1] += 1;                                  \
                        v_bf16_st_tnsr(cq0, out1, s3_); cq0[1] += 1;                                  \
                        {                                                                             \
                            const bfloat128 a0_ = v_bf16_shuffle_b(g0, (uchar256)(0x80u | ((L0) + 0)), 0, q4_undef_bf16()); \
                            const bfloat128 a1_ = v_bf16_shuffle_b(g0, (uchar256)(0x80u | ((L0) + 2)), 0, q4_undef_bf16()); \
                            const bfloat128 a2_ = v_bf16_shuffle_b(g0, (uchar256)(0x80u | ((L0) + 4)), 0, q4_undef_bf16()); \
                            const bfloat128 a3_ = v_bf16_shuffle_b(g0, (uchar256)(0x80u | ((L0) + 6)), 0, q4_undef_bf16()); \
                            v_bf16_st_tnsr(ck00, out3, v_bf16_mul_b(s0_, a0_)); ck00[1] += 1;         \
                            v_bf16_st_tnsr(ck00, out3, v_bf16_mul_b(s1_, a1_)); ck00[1] += 1;         \
                            v_bf16_st_tnsr(ck00, out3, v_bf16_mul_b(s2_, a2_)); ck00[1] += 1;         \
                            v_bf16_st_tnsr(ck00, out3, v_bf16_mul_b(s3_, a3_)); ck00[1] += 1;         \
                            const bfloat128 b0_ = v_bf16_shuffle_b(g1, (uchar256)(0x80u | ((L0) + 0)), 0, q4_undef_bf16()); \
                            const bfloat128 b1_ = v_bf16_shuffle_b(g1, (uchar256)(0x80u | ((L0) + 2)), 0, q4_undef_bf16()); \
                            const bfloat128 b2_ = v_bf16_shuffle_b(g1, (uchar256)(0x80u | ((L0) + 4)), 0, q4_undef_bf16()); \
                            const bfloat128 b3_ = v_bf16_shuffle_b(g1, (uchar256)(0x80u | ((L0) + 6)), 0, q4_undef_bf16()); \
                            v_bf16_st_tnsr(ck10, out3, v_bf16_mul_b(s0_, b0_)); ck10[1] += 1;         \
                            v_bf16_st_tnsr(ck10, out3, v_bf16_mul_b(s1_, b1_)); ck10[1] += 1;         \
                            v_bf16_st_tnsr(ck10, out3, v_bf16_mul_b(s2_, b2_)); ck10[1] += 1;         \
                            v_bf16_st_tnsr(ck10, out3, v_bf16_mul_b(s3_, b3_)); ck10[1] += 1;         \
                        }                                                                             \
                        {                                                                             \
                            const bfloat128 a0_ = v_bf16_shuffle_b(e0, (uchar256)(0x80u | ((L0) + 0)), 0, q4_undef_bf16()); \
                            const bfloat128 a1_ = v_bf16_shuffle_b(e0, (uchar256)(0x80u | ((L0) + 2)), 0, q4_undef_bf16()); \
                            const bfloat128 a2_ = v_bf16_shuffle_b(e0, (uchar256)(0x80u | ((L0) + 4)), 0, q4_undef_bf16()); \
                            const bfloat128 a3_ = v_bf16_shuffle_b(e0, (uchar256)(0x80u | ((L0) + 6)), 0, q4_undef_bf16()); \
                            v_bf16_st_tnsr(ch00, out5, v_bf16_mul_b(s0_, a0_)); ch00[1] += 1;         \
                            v_bf16_st_tnsr(ch00, out5, v_bf16_mul_b(s1_, a1_)); ch00[1] += 1;         \
                            v_bf16_st_tnsr(ch00, out5, v_bf16_mul_b(s2_, a2_)); ch00[1] += 1;         \
                            v_bf16_st_tnsr(ch00, out5, v_bf16_mul_b(s3_, a3_)); ch00[1] += 1;         \
                            const bfloat128 b0_ = v_bf16_shuffle_b(e1, (uchar256)(0x80u | ((L0) + 0)), 0, q4_undef_bf16()); \
                            const bfloat128 b1_ = v_bf16_shuffle_b(e1, (uchar256)(0x80u | ((L0) + 2)), 0, q4_undef_bf16()); \
                            const bfloat128 b2_ = v_bf16_shuffle_b(e1, (uchar256)(0x80u | ((L0) + 4)), 0, q4_undef_bf16()); \
                            const bfloat128 b3_ = v_bf16_shuffle_b(e1, (uchar256)(0x80u | ((L0) + 6)), 0, q4_undef_bf16()); \
                            v_bf16_st_tnsr(ch10, out5, v_bf16_mul_b(s0_, b0_)); ch10[1] += 1;         \
                            v_bf16_st_tnsr(ch10, out5, v_bf16_mul_b(s1_, b1_)); ch10[1] += 1;         \
                            v_bf16_st_tnsr(ch10, out5, v_bf16_mul_b(s2_, b2_)); ch10[1] += 1;         \
                            v_bf16_st_tnsr(ch10, out5, v_bf16_mul_b(s3_, b3_)); ch10[1] += 1;         \
                        }                                                                             \
                    } while (0)

                    if (kind == 1) {
#pragma nounroll
                        for (int h2 = 0; h2 < 2; ++h2) {
                            const int dg_s = (b2 << 1) | h2;
                            const int rk_base = h2 << 1;
                            const int vb_h = h2 << 4;
#pragma nounroll
                            for (int q2 = 0; q2 < 2; ++q2) {
                                const bfloat128 g0 = v3_bf16_bcast64_8(sc0_bf, dg_s, q2);
                                const bfloat128 g1 = v3_bf16_bcast64_8(sc1_bf, dg_s, q2);
                                const bfloat128 rp = v3_rk_vlm[rk_base + q2];
                                const int vb0 = vb_h + (q2 << 3);
                                V3_Q_EMIT4(rp, 0, vb0,     0);
                                V3_Q_EMIT4(rp, 1, vb0 + 4, 8);
                            }
                        }
                    } else {
#pragma nounroll
                        for (int h2 = 0; h2 < 2; ++h2) {
                            const int dg_s = (b2 << 1) | h2;
                            const int rk_base = h2 << 1;
                            const int vb_h = h2 << 4;
#pragma nounroll
                            for (int q2 = 0; q2 < 2; ++q2) {
                                const bfloat128 g0 = v3_bf16_bcast64_8(sc0_bf, dg_s, q2);
                                const bfloat128 g1 = v3_bf16_bcast64_8(sc1_bf, dg_s, q2);
                                const bfloat128 e0 = v3_bf16_bcast64_8(sc2_bf, dg_s, q2);
                                const bfloat128 e1 = v3_bf16_bcast64_8(sc3_bf, dg_s, q2);
                                const bfloat128 rp = v3_rk_vlm[rk_base + q2];
                                const int vb0 = vb_h + (q2 << 3);
                                V3_K_EMIT4(rp, 0, vb0,     0);
                                V3_K_EMIT4(rp, 1, vb0 + 4, 8);
                            }
                        }
                    }
#undef V3_Q_EMIT4
#undef V3_K_EMIT4
                }
                if (batched_seq ? (q4 == 1) : (sc == last_sc)) {
                    const bfloat128 ws_o = v3_bw_vlm[7];
                    v_bf16_st_tnsr((int5){col, 0, hist_s, 0, 0}, out6, v_bf16_mul_b(v3_bw_vlm[4], ws_o));
                    v_bf16_st_tnsr((int5){col, 1, hist_s, 0, 0}, out6, v_bf16_mul_b(v3_bw_vlm[5], ws_o));
                    v_bf16_st_tnsr((int5){col, 2, hist_s, 0, 0}, out6, v_bf16_mul_b(v3_bw_vlm[6], ws_o));
                }
            }
        }
        return;
    }
#endif

// =====================================================================================================
// MODE 1: `tril32_c256` — Zero-exp Rank-1 + 3-TIER ZERO-REGRESSION REAL-WEIGHT FAST-DECAY ENGINE!
// =====================================================================================================
#if (Q4_GDNV3_MODE_MASK & 0x02)
    if (mode == 1) {
        const uint64 u_mod16 = u_lanes & 15u;
        const float64 z0 = 0.0f;
        const float128 z128 = {0.0f, 0.0f};
        const ushort128 u16_lid = read_lane_id_2b_b();
        const bfloat128 zb = (bfloat128)0.0bf;
        const bfloat128 k_one = (bfloat128)(bf16)1.0f;
        const uint64 z_dyn = (uint64)((flags & 0x40000000) >> 30);
#define V3_MK_SH(V) ({ const uint64 t_ = z_dyn + ((unsigned int)(V) * 0x01010101u); *((const uchar256*)&t_); })
        const uchar256 sh0  = V3_MK_SH(128), sh1  = V3_MK_SH(129), sh2  = V3_MK_SH(130), sh3  = V3_MK_SH(131);
        const uchar256 sh4  = V3_MK_SH(132), sh5  = V3_MK_SH(133), sh6  = V3_MK_SH(134), sh7  = V3_MK_SH(135);
#undef V3_MK_SH

        for (int item = start[1]; item < end[1]; ++item) {
            // 2-quarter paired coprime mapping: keeps A64 pair & s_ab/s_kkt L0-hot while giving 5-6 distinct heads/core!
            // Matches pack64 half_sel==3 & half_sel==1 bijection!
            const int is_odd_q = item & 1;                      // 0 or 1
            const int h        = (((item >> 1) & 31) * 7) & 31; // 0..31 coprime-permuted
            const int pair     = Q4_GDNV3_C128 ? 0 : ((item >> 6) & 1);
            const int q        = (pair << 1) | is_odd_q;        // 0..1 (C=128) or 0..3 (C=256)
            const int ch       = Q4_GDNV3_C128 ? (item >> 6) : (item >> 7); // 0..N-1
            const int b256 = (ch << 5) | h;
            const int b64  = Q4_GDNV3_C128 ? b256 : ((b256 << 1) | pair);
            const int b32  = Q4_GDNV3_C128 ? ((b256 << 1) | is_odd_q) : ((b256 << 2) | q);
            const int h_kv = h >> 1;
            const int col0 = q << 6;            // 0, 64, 128, 192
            const int span_ok  = (s_i32_ld_g((__global__ int*)gen_addr((int5){1, h, ch, 0, 0}, in2)) != 0);
            const int diag_all = (!span_ok) && (s_i32_ld_g((__global__ int*)gen_addr((int5){2, h, ch, 0, 0}, in2)) != 0);
            int d16_mask = diag_all ? 15 : 0;
            if (!span_ok && !diag_all) {
#pragma nounroll
                for (int d = 0; d < 4; ++d) {
                    if (s_i32_ld_g((__global__ int*)gen_addr((int5){(d << 4) | (4 + q), h, ch, 0, 0}, in2)) != 0)
                        d16_mask |= (1 << d);
                }
            }
            const int diag_q4 = (d16_mask == 15);

            if (diag_q4) {
                int5 c_o32 = {0, 0, b32, 0, 0};
#pragma nounroll
                for (int r = 0; r < 32; ++r) {
                    const bfloat128 id_r = v_bf16_mov_vb(k_one, 0, zb, v_u16_cmp_eq_b(u16_lid, (unsigned short)r), 0);
                    v_bf16_st_tnsr(c_o32, out0, id_r);
                    v_bf16_st_tnsr(c_o32, out1, id_r);
                    v_bf16_st_tnsr(c_o32, out2, zb);
                    c_o32[1] += 1;
                }
            } else {

            // ---- 1. Load & scale 64x64 strictly lower-triangular block B into v3_rows64[0..63] + emit A32 (out2)! ----
            // Uses per-16-row (`dg=0..3`) diag16 skip + Tier 2 rank-1 (`d16 <= 170` covers up to g_avg = -11.0 in ZERO exp!)
            int5 c_oa32 = {0, 0, b32, 0, 0};
            {
                int5 c_k = {col0, col0, h_kv, ch, 0};
                float64 uneg_base = z0, nbupos_base = z0, gc_loc = z0, nb_loc = z0;
                int all_r1 = span_ok;
                float g_b64 = 0.0f, g_e64 = 0.0f;
                int ok_64 = 0;
                if (span_ok) {
                    uneg_base   = v_f32_ld_tnsr_b((int5){col0, h, ch, 6, 0}, in1);
                    nbupos_base = v_f32_ld_tnsr_b((int5){col0, h, ch, 7, 0}, in1);
                } else {
                    gc_loc = v_f32_ld_tnsr_b((int5){col0, h, ch, 0, 0}, in1);
                    nb_loc = -v_f32_ld_tnsr_b((int5){col0, h, ch, 1, 0}, in1);
                    g_b64 = s_f32_ld_g((__global__ float*)gen_addr((int5){col0,      h, ch, 0, 0}, in1));
                    g_e64 = s_f32_ld_g((__global__ float*)gen_addr((int5){col0 + 63, h, ch, 0, 0}, in1));
                    ok_64 = ((g_b64 - g_e64) <= 170.0f);
                }
#pragma nounroll
                for (int dg = 0; dg < 4; ++dg) {
                    const int r_dg = dg << 4;
                    const int emit_a32 = (dg >= 2);
                    const int is_d16 = (d16_mask >> dg) & 1;
                    if (is_d16) {
                        c_k[1] += 16;
#pragma nounroll
                        for (int r = 0; r < 16; ++r) {
                            v3_rows64[r_dg + r] = z0;
                            v_bf16_st_tnsr(c_oa32, out2, zb, 0, emit_a32, 0); c_oa32[1] += emit_a32;
                        }
                        continue;
                    }
                    int use_r1 = all_r1;
                    float64 uneg_f = uneg_base, nbupos_f = nbupos_base;
                    if (!all_r1) {
                        const int rb = col0 + (dg << 4);
                        const float g_b = ok_64 ? g_b64 : s_f32_ld_g((__global__ float*)gen_addr((int5){rb,      h, ch, 0, 0}, in1));
                        const float g_e = ok_64 ? g_e64 : s_f32_ld_g((__global__ float*)gen_addr((int5){rb + 15, h, ch, 0, 0}, in1));
                        const float d16 = g_b - g_e;
                        if (d16 <= 170.0f) {
                            const float64 mid = (float64)(g_b - (d16 > 168.0f ? 84.0f : 0.5f * d16));
                            const float64 gc_c = v_f32_max_b(gc_loc, (float64)g_e);
                            const float128 ep = v3_exp_any_x2((float128){gc_loc - mid, mid - gc_c});
                            nbupos_f = ep.v1 * nb_loc;
                            uneg_f   = ep.v2;
                            use_r1   = 1;
                            if (ok_64) { nbupos_base = nbupos_f; uneg_base = uneg_f; all_r1 = 1; }
                        }
                    }
                    if (use_r1) {
                        const float64 nb_lo = v3_rep_dg_dyn(nbupos_f, dg);
                        const float64 nb_hi = v_f32_mov_group_b(nb_lo, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32());
#pragma nounroll
                        for (int q4 = 0; q4 < 4; ++q4) {
                            const int r = r_dg + (q4 << 2);
                            const float64 nb_g = (q4 < 2) ? nb_lo : nb_hi;
                            const int hi = q4 & 1;
                            const uchar256 m0 = hi ? sh4 : sh0, m1 = hi ? sh5 : sh1, m2 = hi ? sh6 : sh2, m3 = hi ? sh7 : sh3;
                            const float64 k0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c_k, in0), SW_LINEAR).v1; c_k[1] += 1;
                            const float64 k1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c_k, in0), SW_LINEAR).v1; c_k[1] += 1;
                            const float64 k2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c_k, in0), SW_LINEAR).v1; c_k[1] += 1;
                            const float64 k3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c_k, in0), SW_LINEAR).v1; c_k[1] += 1;
                            const float128 ku01 = v_f32_mul_x2_b((float128){k0, k1}, uneg_f, uneg_f);
                            const float128 ku23 = v_f32_mul_x2_b((float128){k2, k3}, uneg_f, uneg_f);
                            const float64 s0 = v_f32_shuffle_b(nb_g, m0, 0, q4_undef_f32());
                            const float64 s1 = v_f32_shuffle_b(nb_g, m1, 0, q4_undef_f32());
                            const float64 s2 = v_f32_shuffle_b(nb_g, m2, 0, q4_undef_f32());
                            const float64 s3 = v_f32_shuffle_b(nb_g, m3, 0, q4_undef_f32());
                            const float128 p01 = v_f32_mul_x2_b(ku01, s0, s1);
                            const float128 p23 = v_f32_mul_x2_b(ku23, s2, s3);
                            v_bf16_st_tnsr(c_oa32, out2, convert_float128_to_bfloat128((float128){p01.v1, z0}, SW_LINEAR), 0, emit_a32, 0); c_oa32[1] += emit_a32;
                            v_bf16_st_tnsr(c_oa32, out2, convert_float128_to_bfloat128((float128){p01.v2, z0}, SW_LINEAR), 0, emit_a32, 0); c_oa32[1] += emit_a32;
                            v_bf16_st_tnsr(c_oa32, out2, convert_float128_to_bfloat128((float128){p23.v1, z0}, SW_LINEAR), 0, emit_a32, 0); c_oa32[1] += emit_a32;
                            v_bf16_st_tnsr(c_oa32, out2, convert_float128_to_bfloat128((float128){p23.v2, z0}, SW_LINEAR), 0, emit_a32, 0); c_oa32[1] += emit_a32;
                            v3_rows64[r + 0] = v_f32_mov_vb(z0, 0, p01.v1, v_u32_cmp_geq_b(u_lanes, (uint64)(r + 0)), 0);
                            v3_rows64[r + 1] = v_f32_mov_vb(z0, 0, p01.v2, v_u32_cmp_geq_b(u_lanes, (uint64)(r + 1)), 0);
                            v3_rows64[r + 2] = v_f32_mov_vb(z0, 0, p23.v1, v_u32_cmp_geq_b(u_lanes, (uint64)(r + 2)), 0);
                            v3_rows64[r + 3] = v_f32_mov_vb(z0, 0, p23.v2, v_u32_cmp_geq_b(u_lanes, (uint64)(r + 3)), 0);
                        }
                    } else {
                        // Tier 3: 4-row interleaved exact FP32 deg-3 exp (`V3_EXP_NEG_X2_PAIR`: 0 NOPs, 0 mov.i8!)
                        const float64 gc_lo = v3_rep_dg_dyn(gc_loc, dg);
                        const float64 gc_hi = v_f32_mov_group_b(gc_lo, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32());
                        const float64 nb_lo = v3_rep_dg_dyn(nb_loc, dg);
                        const float64 nb_hi = v_f32_mov_group_b(nb_lo, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32());
#pragma nounroll
                        for (int q4 = 0; q4 < 4; ++q4) {
                            const int r = r_dg + (q4 << 2);
                            const float64 gc_g = (q4 < 2) ? gc_lo : gc_hi;
                            const float64 nb_g = (q4 < 2) ? nb_lo : nb_hi;
                            const int hi = q4 & 1;
                            const uchar256 m0 = hi ? sh4 : sh0, m1 = hi ? sh5 : sh1, m2 = hi ? sh6 : sh2, m3 = hi ? sh7 : sh3;
                            const float64 g0 = v_f32_shuffle_b(gc_g, m0, 0, q4_undef_f32());
                            const float64 g1 = v_f32_shuffle_b(gc_g, m1, 0, q4_undef_f32());
                            const float64 g2 = v_f32_shuffle_b(gc_g, m2, 0, q4_undef_f32());
                            const float64 g3 = v_f32_shuffle_b(gc_g, m3, 0, q4_undef_f32());
                            float128 e01 = z128, e23 = z128;
#pragma nounroll
                            for (int p2 = 0; p2 < 2; ++p2) {
                                const float128 d_ = (p2 == 0)
                                    ? (float128){v_f32_min_b(g0 - gc_loc, z0), v_f32_min_b(g1 - gc_loc, z0)}
                                    : (float128){v_f32_min_b(g2 - gc_loc, z0), v_f32_min_b(g3 - gc_loc, z0)};
                                const float128 ex_ = v3_exp_neg_x2(d_);
                                if (p2 == 0) e01 = ex_; else e23 = ex_;
                            }
                            const float64 s0 = v_f32_shuffle_b(nb_g, m0, 0, q4_undef_f32());
                            const float64 s1 = v_f32_shuffle_b(nb_g, m1, 0, q4_undef_f32());
                            const float64 s2 = v_f32_shuffle_b(nb_g, m2, 0, q4_undef_f32());
                            const float64 s3 = v_f32_shuffle_b(nb_g, m3, 0, q4_undef_f32());
                            const float64 k0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c_k, in0), SW_LINEAR).v1; c_k[1] += 1;
                            const float64 k1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c_k, in0), SW_LINEAR).v1; c_k[1] += 1;
                            const float64 k2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c_k, in0), SW_LINEAR).v1; c_k[1] += 1;
                            const float64 k3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c_k, in0), SW_LINEAR).v1; c_k[1] += 1;
                            const float128 m01 = v_f32_mul_x2_b(e01, s0, s1);
                            const float128 m23 = v_f32_mul_x2_b(e23, s2, s3);
                            const float128 p01 = v_f32_mul_x2_b((float128){k0, k1}, m01.v1, m01.v2);
                            const float128 p23 = v_f32_mul_x2_b((float128){k2, k3}, m23.v1, m23.v2);
                            v_bf16_st_tnsr(c_oa32, out2, convert_float128_to_bfloat128((float128){p01.v1, z0}, SW_LINEAR), 0, emit_a32, 0); c_oa32[1] += emit_a32;
                            v_bf16_st_tnsr(c_oa32, out2, convert_float128_to_bfloat128((float128){p01.v2, z0}, SW_LINEAR), 0, emit_a32, 0); c_oa32[1] += emit_a32;
                            v_bf16_st_tnsr(c_oa32, out2, convert_float128_to_bfloat128((float128){p23.v1, z0}, SW_LINEAR), 0, emit_a32, 0); c_oa32[1] += emit_a32;
                            v_bf16_st_tnsr(c_oa32, out2, convert_float128_to_bfloat128((float128){p23.v2, z0}, SW_LINEAR), 0, emit_a32, 0); c_oa32[1] += emit_a32;
                            v3_rows64[r + 0] = v_f32_mov_vb(z0, 0, p01.v1, v_u32_cmp_geq_b(u_lanes, (uint64)(r + 0)), 0);
                            v3_rows64[r + 1] = v_f32_mov_vb(z0, 0, p01.v2, v_u32_cmp_geq_b(u_lanes, (uint64)(r + 1)), 0);
                            v3_rows64[r + 2] = v_f32_mov_vb(z0, 0, p23.v1, v_u32_cmp_geq_b(u_lanes, (uint64)(r + 2)), 0);
                            v3_rows64[r + 3] = v_f32_mov_vb(z0, 0, p23.v2, v_u32_cmp_geq_b(u_lanes, (uint64)(r + 3)), 0);
                        }
                    }
                }
            }

            // ---- 2. STEP A: Pack all 4 diagonal 16x16 blocks -> v3_diag16[0..15] & invert simultaneously (EXACT FP32!) ----
#pragma nounroll
            for (int r = 0; r < 16; ++r) {
                const float64 p01 = v_f32_mov_dual_group_all_b(v3_rows64[16 + r], DM_ALL_MASK, 0,1,2,3, MkWrA(0,3,0,0), v3_rows64[r]);
                const float64 p23 = v_f32_mov_dual_group_all_b(v3_rows64[48 + r], DM_ALL_MASK, 0,1,2,3, MkWrA(0,0,0,3), v3_rows64[32 + r]);
                v3_diag16[r]      = v_f32_mov_dual_group_all_b(p23,               DM_ALL_MASK, 0,1,2,3, MkWrA(0,0,3,3), p01);
            }
#pragma nounroll
            for (int row = 1; row < 8; ++row) {
                const float64 orig = v3_diag16[row];
                float128 acc0 = {orig, z0}, acc1 = z128;
                V3_TRIL_MAC8_X2_ARR(v3_diag16, orig, 0, sh0, sh1, sh2, sh3, sh4, sh5, sh6, sh7);
                const float128 s = v_f32_add_x2_b(acc0, acc1.v1, acc1.v2);
                v3_diag16[row] = s.v1 + s.v2;
            }
#pragma nounroll
            for (int row = 8; row < 16; ++row) {
                const float64 orig = v3_diag16[row];
                float128 acc0 = {orig, z0}, acc1 = z128;
                V3_TRIL_MAC8_X2_ARR(v3_diag16, orig, 0, sh0, sh1, sh2, sh3, sh4, sh5, sh6, sh7);
                V3_TRIL_MAC8_X2_ARR(v3_diag16, v_f32_mov_group_b(orig, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32()), 8, sh0, sh1, sh2, sh3, sh4, sh5, sh6, sh7);
                const float128 s = v_f32_add_x2_b(acc0, acc1.v1, acc1.v2);
                v3_diag16[row] = s.v1 + s.v2;
            }

            int5 c_o32 = {0, 0, b32, 0, 0};
#pragma nounroll
            for (int r = 0; r < 16; ++r) {
                const float64 d = v_f32_mov_vb((float64)1.0f, 0, v3_diag16[r], v_u32_cmp_eq_b(u_mod16, (uint64)r), 0);
                v3_diag16[r] = d;
                v3_tmp16[r]  = v_f32_mov_dual_group_all_b(d, DM_ALL_MASK, 0,0,2,2, MkWrA(3,3,3,3), q4_undef_f32());
                const float64 d00_z = v_f32_mov_dual_group_all_b(d, DM_ALL_MASK, 0,0,0,0, MkWrA(3,0,0,0), z0);
                const float64 d22_z = v_f32_mov_dual_group_all_b(d, DM_ALL_MASK, 2,0,0,0, MkWrA(3,0,0,0), z0);
                v_bf16_st_tnsr(c_o32, out0, convert_float128_to_bfloat128((float128){d00_z, z0}, SW_LINEAR));
                v_bf16_st_tnsr(c_o32, out1, convert_float128_to_bfloat128((float128){d22_z, z0}, SW_LINEAR));
                c_o32[1] += 1;
            }

            // ---- 3. STEP B: T_16 = B10 @ D_even (exact FP32!) ----
#pragma nounroll
            for (int r4 = 0; r4 < 16; r4 += 4) {
                const float64 b0 = v_f32_mov_dual_group_all_b(v3_rows64[48 + r4 + 0], DM_ALL_MASK, 0,0,2,2, MkWrA(0,0,3,0), v3_rows64[16 + r4 + 0]);
                const float64 b1 = v_f32_mov_dual_group_all_b(v3_rows64[48 + r4 + 1], DM_ALL_MASK, 0,0,2,2, MkWrA(0,0,3,0), v3_rows64[16 + r4 + 1]);
                const float64 b2 = v_f32_mov_dual_group_all_b(v3_rows64[48 + r4 + 2], DM_ALL_MASK, 0,0,2,2, MkWrA(0,0,3,0), v3_rows64[16 + r4 + 2]);
                const float64 b3 = v_f32_mov_dual_group_all_b(v3_rows64[48 + r4 + 3], DM_ALL_MASK, 0,0,2,2, MkWrA(0,0,3,0), v3_rows64[16 + r4 + 3]);
                const float64 bpa = v_f32_mov_dual_group_all_b(b1, DM_ALL_MASK, 0,0,2,2, MkWrA(0,3,0,3), b0);
                const float64 bpb = v_f32_mov_dual_group_all_b(b3, DM_ALL_MASK, 0,0,2,2, MkWrA(0,3,0,3), b2);
                float128 acc0a = z128, acc1a = z128, acc0b = z128, acc1b = z128;
                V3_TRIL_MAC8_2PAIR(v3_tmp16, bpa, bpb, 0, sh0, sh1, sh2, sh3, sh4, sh5, sh6, sh7);
                V3_TRIL_MAC8_2PAIR(v3_tmp16, v_f32_mov_group_b(bpa, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32()), v_f32_mov_group_b(bpb, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32()), 8, sh0, sh1, sh2, sh3, sh4, sh5, sh6, sh7);
                const float128 sa = v_f32_add_x2_b(acc0a, acc1a.v1, acc1a.v2);
                const float128 sb = v_f32_add_x2_b(acc0b, acc1b.v1, acc1b.v2);
                const float64 tpa = sa.v1 + sa.v2, tpb = sb.v1 + sb.v2;
                v3_rows64[r4 + 0] = v_f32_mov_dual_group_all_b(tpa, DM_ALL_MASK, 0,0,2,2, MkWrA(3,3,3,3), q4_undef_f32());
                v3_rows64[r4 + 1] = v_f32_mov_dual_group_all_b(tpa, DM_ALL_MASK, 1,1,3,3, MkWrA(3,3,3,3), q4_undef_f32());
                v3_rows64[r4 + 2] = v_f32_mov_dual_group_all_b(tpb, DM_ALL_MASK, 0,0,2,2, MkWrA(3,3,3,3), q4_undef_f32());
                v3_rows64[r4 + 3] = v_f32_mov_dual_group_all_b(tpb, DM_ALL_MASK, 1,1,3,3, MkWrA(3,3,3,3), q4_undef_f32());
            }

            // ---- 4. STEP C: Off_16 = D_odd @ T_16 -> emit D32_e (out0) & D32_o (out1) rows 16..31! ----
#pragma nounroll
            for (int r4 = 0; r4 < 16; r4 += 4) {
                const float64 d0 = v3_diag16[r4 + 0], d1 = v3_diag16[r4 + 1];
                const float64 d2 = v3_diag16[r4 + 2], d3 = v3_diag16[r4 + 3];
                const float64 dpa = v_f32_mov_dual_group_all_b(d0, DM_ALL_MASK, 1,1,3,3, MkWrA(3,0,3,0), d1);
                const float64 dpb = v_f32_mov_dual_group_all_b(d2, DM_ALL_MASK, 1,1,3,3, MkWrA(3,0,3,0), d3);
                float128 acc0a = z128, acc1a = z128, acc0b = z128, acc1b = z128;
                V3_TRIL_MAC8_2PAIR(v3_rows64, dpa, dpb, 0, sh0, sh1, sh2, sh3, sh4, sh5, sh6, sh7);
                if (r4 >= 8) {
                    V3_TRIL_MAC8_2PAIR(v3_rows64, v_f32_mov_group_b(dpa, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32()), v_f32_mov_group_b(dpb, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32()), 8, sh0, sh1, sh2, sh3, sh4, sh5, sh6, sh7);
                }
                const float128 sa = v_f32_add_x2_b(acc0a, acc1a.v1, acc1a.v2);
                const float128 sb = v_f32_add_x2_b(acc0b, acc1b.v1, acc1b.v2);
                const float64 offa = sa.v1 + sa.v2, offb = sb.v1 + sb.v2;
#pragma nounroll
                for (int h2 = 0; h2 < 2; ++h2) {
                    const float64 offp = (h2 == 0) ? offa : offb;
                    const float64 da   = (h2 == 0) ? d0   : d2;
                    const float64 db   = (h2 == 0) ? d1   : d3;
                    const float64 e0   = v_f32_mov_dual_group_all_b(offp, DM_ALL_MASK, 0,0,0,0, MkWrA(3,0,0,0), da);
                    const float64 e1   = v_f32_mov_dual_group_all_b(offp, DM_ALL_MASK, 1,0,0,0, MkWrA(3,0,0,0), db);
                    const float64 d0_z = v_f32_mov_dual_group_all_b(e0,   DM_ALL_MASK, 0,1,0,0, MkWrA(3,3,0,0), z0);
                    const float64 d1_z = v_f32_mov_dual_group_all_b(e1,   DM_ALL_MASK, 0,1,0,0, MkWrA(3,3,0,0), z0);
                    const float64 o0   = v_f32_mov_dual_group_all_b(offp, DM_ALL_MASK, 2,0,0,0, MkWrA(3,0,0,0),
                                         v_f32_mov_dual_group_all_b(da,   DM_ALL_MASK, 0,3,0,0, MkWrA(0,3,0,0), z0));
                    const float64 o1   = v_f32_mov_dual_group_all_b(offp, DM_ALL_MASK, 3,0,0,0, MkWrA(3,0,0,0),
                                         v_f32_mov_dual_group_all_b(db,   DM_ALL_MASK, 0,3,0,0, MkWrA(0,3,0,0), z0));
                    v_bf16_st_tnsr(c_o32, out0, convert_float128_to_bfloat128((float128){d0_z, z0}, SW_LINEAR));
                    v_bf16_st_tnsr(c_o32, out1, convert_float128_to_bfloat128((float128){o0,   z0}, SW_LINEAR));
                    c_o32[1] += 1;
                    v_bf16_st_tnsr(c_o32, out0, convert_float128_to_bfloat128((float128){d1_z, z0}, SW_LINEAR));
                    v_bf16_st_tnsr(c_o32, out1, convert_float128_to_bfloat128((float128){o1,   z0}, SW_LINEAR));
                    c_o32[1] += 1;
                }
            }
            } // end if (!diag_q4)

            // ---- 5. STEP E: Emit A64 (out3, 32x64) [& A128 (out4, 32x128) when !is_c128] — Unified 3-Tier Pure-BF16 Engine! ----
            {
                const int a64_c0  = pair << 7;
                const int a64_r0  = a64_c0 + 64 + (is_odd_q ? 32 : 0);
                const int a128_r0 = 128 + (q << 5);
                const int n_parts = Q4_GDNV3_C128 ? 1 : 2;
#pragma nounroll
                for (int part = 0; part < n_parts; ++part) {
                    const int c0_g    = (part == 0) ? a64_c0 : 0;
                    const int cmax_i  = (part == 0) ? (a64_c0 + 63) : 127;
                    const int r0_g    = (part == 0) ? a64_r0 : a128_r0;
                    const int hi_base = (part == 0) ? (a64_c0 + 64) : (128 + ((q >> 1) << 6));
                    int5 ck = {c0_g, r0_g, h_kv, ch, 0};
                    int5 co = {0, (part == 0) ? (is_odd_q ? 32 : 0) : (q << 5), (part == 0) ? b64 : b256, 0, 0};

                    int use_bf_r1 = span_ok;
                    bfloat128 uneg_bf = zb, nbupos_bf = zb;
                    float g_cmax = 0.0f;
                    if (span_ok) {
                        const float64 u0 = v_f32_ld_tnsr_b((int5){c0_g, h, ch, 6, 0}, in1);
                        const float64 u1 = (part == 0) ? z0 : v_f32_ld_tnsr_b((int5){64, h, ch, 6, 0}, in1);
                        uneg_bf   = convert_float128_to_bfloat128((float128){u0, u1}, SW_LINEAR);
                        nbupos_bf = convert_float128_to_bfloat128((float128){v_f32_ld_tnsr_b((int5){hi_base, h, ch, 7, 0}, in1), z0}, SW_LINEAR);
                    } else {
                        const float g_rmin = s_f32_ld_g((__global__ float*)gen_addr((int5){r0_g,   h, ch, 0, 0}, in1));
                        g_cmax = s_f32_ld_g((__global__ float*)gen_addr((int5){cmax_i, h, ch, 0, 0}, in1));
                        if ((g_rmin - g_cmax) < -13.0f) {
                            // Tier 1: skips >90% of fast-decay off-diag blocks in ~32 cycles!
#pragma nounroll
                            for (int r = 0; r < 32; ++r) {
                                v_bf16_st_tnsr(co, out3, zb, 0, part == 0, 0);
                                v_bf16_st_tnsr(co, out4, zb, 0, part != 0, 0);
                                co[1] += 1;
                            }
                            continue;
                        }
                        const float g_rmax = s_f32_ld_g((__global__ float*)gen_addr((int5){r0_g + 31, h, ch, 0, 0}, in1));
                        const float d_r = g_rmin - g_rmax;
                        if (d_r <= 170.0f) {
                            // Tier 2: 32-Row-Span Pure-128-Lane BF16 Rank-1 (covers ALL heads up to g_avg=-5.3 at 0/32 speed!)
                            const float64 mid = (float64)(g_rmin - (d_r > 168.0f ? 84.0f : 0.5f * d_r));
                            const float64 gc0 = v_f32_ld_tnsr_b((int5){c0_g, h, ch, 0, 0}, in1);
                            const float64 gc1 = (part == 0) ? gc0 : v_f32_ld_tnsr_b((int5){64, h, ch, 0, 0}, in1);
                            const float64 gc_hi = v_f32_ld_tnsr_b((int5){hi_base, h, ch, 0, 0}, in1);
                            const float64 nb_f  = -v_f32_ld_tnsr_b((int5){hi_base, h, ch, 1, 0}, in1);
                            float128 un_l = z128, up_l = z128;
#pragma nounroll
                            for (int ei = 0; ei < 2; ++ei) {
                                const float128 ex = v3_exp_any_x2((ei == 0) ? (float128){mid - gc0, mid - gc1} : (float128){gc_hi - mid, z0});
                                if (ei == 0) un_l = ex; else up_l = ex;
                            }
                            uneg_bf   = convert_float128_to_bfloat128((float128){un_l.v1, (part == 0) ? z0 : un_l.v2}, SW_LINEAR);
                            nbupos_bf = convert_float128_to_bfloat128((float128){up_l.v1 * nb_f, z0}, SW_LINEAR);
                            use_bf_r1 = 1;
                        }
                    }

                    if (use_bf_r1) {
#pragma nounroll
                        for (int h2 = 0; h2 < 2; ++h2) {
                            const bfloat128 nb_g = v3_bf16_bcast64_16(nbupos_bf, is_odd_q, h2);
                            uchar256 m0 = (uchar256)0x80u, m1 = (uchar256)0x81u, m2 = (uchar256)0x82u, m3 = (uchar256)0x83u;
#pragma nounroll
                            for (int q4 = 0; q4 < 4; ++q4) {
                                const bfloat128 s0 = v_bf16_shuffle_b(nb_g, m0, 0, q4_undef_bf16());
                                const bfloat128 s1 = v_bf16_shuffle_b(nb_g, m1, 0, q4_undef_bf16());
                                const bfloat128 s2 = v_bf16_shuffle_b(nb_g, m2, 0, q4_undef_bf16());
                                const bfloat128 s3 = v_bf16_shuffle_b(nb_g, m3, 0, q4_undef_bf16());
                                m0 += (uchar256)4u; m1 += (uchar256)4u; m2 += (uchar256)4u; m3 += (uchar256)4u;
                                const bfloat128 k0 = v_bf16_ld_tnsr_b(ck, in0); ck[1] += 1;
                                const bfloat128 k1 = v_bf16_ld_tnsr_b(ck, in0); ck[1] += 1;
                                const bfloat128 k2 = v_bf16_ld_tnsr_b(ck, in0); ck[1] += 1;
                                const bfloat128 k3 = v_bf16_ld_tnsr_b(ck, in0); ck[1] += 1;
                                const bfloat128 y0 = v_bf16_mul_b(k0, v_bf16_mul_b(uneg_bf, s0));
                                const bfloat128 y1 = v_bf16_mul_b(k1, v_bf16_mul_b(uneg_bf, s1));
                                const bfloat128 y2 = v_bf16_mul_b(k2, v_bf16_mul_b(uneg_bf, s2));
                                const bfloat128 y3 = v_bf16_mul_b(k3, v_bf16_mul_b(uneg_bf, s3));
                                if (part == 0) {
                                    v_bf16_st_tnsr(co, out3, y0); co[1] += 1;
                                    v_bf16_st_tnsr(co, out3, y1); co[1] += 1;
                                    v_bf16_st_tnsr(co, out3, y2); co[1] += 1;
                                    v_bf16_st_tnsr(co, out3, y3); co[1] += 1;
                                } else {
                                    v_bf16_st_tnsr(co, out4, y0); co[1] += 1;
                                    v_bf16_st_tnsr(co, out4, y1); co[1] += 1;
                                    v_bf16_st_tnsr(co, out4, y2); co[1] += 1;
                                    v_bf16_st_tnsr(co, out4, y3); co[1] += 1;
                                }
                            }
                        }
                    } else {
                        // Tier 3: O(1) prefix-row truncation ({4, 16, 32} rows via 2 hoisted scalar loads) + exact FP32 deg-3 exp!
                        const float g_r4  = s_f32_ld_g((__global__ float*)gen_addr((int5){r0_g + 4,  h, ch, 0, 0}, in1));
                        const float g_r16 = s_f32_ld_g((__global__ float*)gen_addr((int5){r0_g + 16, h, ch, 0, 0}, in1));
                        const int n_nz = ((g_r4 - g_cmax) < -13.0f) ? 4 : (((g_r16 - g_cmax) < -13.0f) ? 16 : 32);
                        const float64 gc0   = v_f32_ld_tnsr_b((int5){c0_g,    h, ch, 0, 0}, in1);
                        const float64 gc1   = (part == 0) ? gc0 : v_f32_ld_tnsr_b((int5){64, h, ch, 0, 0}, in1);
                        const float64 gc_hi = v_f32_ld_tnsr_b((int5){hi_base, h, ch, 0, 0}, in1);
                        const float64 nb_f  = -v_f32_ld_tnsr_b((int5){hi_base, h, ch, 1, 0}, in1);
#pragma nounroll
                        for (int h2 = 0; h2 < 2; ++h2) {
                            const int rem_nz = n_nz - (h2 << 4);
                            const int r_lim  = (rem_nz <= 0) ? 0 : ((rem_nz > 16) ? 16 : rem_nz);
                            const float64 gc_g = v3_rep_dg_dyn(gc_hi, (is_odd_q << 1) | h2);
                            const float64 nb_g = v3_rep_dg_dyn(nb_f,  (is_odd_q << 1) | h2);
#pragma nounroll
                            for (int r = 0; r < r_lim; ++r) {
                                const int db = 0x80 | ((r & 8) << 2) | (r & 7);
                                const float64 g0 = v_f32_shuffle_b(gc_g, (uchar256)db, 0, q4_undef_f32());
                                const float128 e0 = v3_exp_neg_x2((float128){v_f32_min_b(g0 - gc0, z0), v_f32_min_b(g0 - gc1, z0)});
                                const float64 s0 = v_f32_shuffle_b(nb_g, (uchar256)db, 0, q4_undef_f32());
                                const float128 k0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(ck, in0), SW_LINEAR); ck[1] += 1;
                                const float128 m0 = v_f32_mul_x2_b(e0, s0, s0);
                                const float128 y0 = v_f32_mul_x2_b(k0, m0.v1, m0.v2);
                                const bfloat128 yb = convert_float128_to_bfloat128(y0, SW_LINEAR);
                                v_bf16_st_tnsr(co, out3, yb, 0, part == 0, 0);
                                v_bf16_st_tnsr(co, out4, yb, 0, part != 0, 0);
                                co[1] += 1;
                            }
#pragma nounroll
                            for (int r = r_lim; r < 16; ++r) {
                                v_bf16_st_tnsr(co, out3, zb, 0, part == 0, 0);
                                v_bf16_st_tnsr(co, out4, zb, 0, part != 0, 0);
                                co[1] += 1;
                            }
                        }
                    }
                }
            }
        }
        return;
    }
#endif

// =====================================================================================================
// MODE 1 (WAVE 6 `0x40`): `tril64_c256` — Fused Exact FP32 `16->32->64` Inverse + A64/A128!
//   Eliminates `s_d32_e/o`, `s_a32`, `MME dbl32 x2` (7.81 us @ 4.3 TF), AND `TPC pack64` (4.70 us)!
//   Outputs: out0=s_d64_e [64,64,64*N], out1=s_d64_o [64,64,64*N], out3=s_a64, out4=s_a128.
// =====================================================================================================
#if (Q4_GDNV3_MODE_MASK & 0x40)
    if (mode == 1) {
        const uint64 u_mod16 = u_lanes & 15u;
        const float64 z0 = 0.0f;
        const float128 z128 = {0.0f, 0.0f};
        const ushort128 u16_lid = read_lane_id_2b_b();
        const bfloat128 zb = (bfloat128)0.0bf;
        const bfloat128 k_one = (bfloat128)(bf16)1.0f;
        const uint64 z_dyn = (uint64)((flags & 0x40000000) >> 30);
#define V3_MK_SH(V) ({ const uint64 t_ = z_dyn + ((unsigned int)(V) * 0x01010101u); *((const uchar256*)&t_); })
        const uchar256 sh0 = V3_MK_SH(128), sh1 = V3_MK_SH(129), sh2 = V3_MK_SH(130), sh3 = V3_MK_SH(131);
        const uchar256 sh4 = V3_MK_SH(132), sh5 = V3_MK_SH(133), sh6 = V3_MK_SH(134), sh7 = V3_MK_SH(135);
#undef V3_MK_SH

        for (int item = start[1]; item < end[1]; ++item) {
            // Round-robin coprime head-inner mapping: spreads fast-decay heads evenly across all 24 TPC cores!
            const int h        = ((item & 31) * 7) & 31;        // 0..31 coprime-permuted
            const int q        = (item >> 5) & 3;               // 0..3
            const int is_odd_q = q & 1;                         // 0 -> out0 (s_d64_e), 1 -> out1 (s_d64_o)
            const int pair     = q >> 1;                        // 0 or 1
            const int ch       = item >> 7;                     // 0..N-1
            const int b256 = (ch << 5) | h;
            const int b64  = (b256 << 1) | pair;
            const int h_kv = h >> 1;
            const int col0 = q << 6;                            // 0, 64, 128, 192
            const int span_ok  = (s_i32_ld_g((__global__ int*)gen_addr((int5){1, h, ch, 0, 0}, in2)) != 0);
            const int diag_all = (!span_ok) && (s_i32_ld_g((__global__ int*)gen_addr((int5){2, h, ch, 0, 0}, in2)) != 0);
            int d16_mask = diag_all ? 15 : 0;
            if (!span_ok && !diag_all) {
#pragma nounroll
                for (int d = 0; d < 4; ++d) {
                    if (s_i32_ld_g((__global__ int*)gen_addr((int5){(d << 4) | (4 + q), h, ch, 0, 0}, in2)) != 0)
                        d16_mask |= (1 << d);
                }
            }
            const int diag_q4 = (d16_mask == 15);

            int5 c_od64 = {0, 0, b64, 0, 0};
            if (diag_q4) {
#pragma nounroll
                for (int r = 0; r < 64; ++r) {
                    const bfloat128 id_r = v_bf16_mov_vb(k_one, 0, zb, v_u16_cmp_eq_b(u16_lid, (unsigned short)r), 0);
                    v_bf16_st_tnsr(c_od64, out0, id_r, 0, !is_odd_q, 0);
                    v_bf16_st_tnsr(c_od64, out1, id_r, 0,  is_odd_q, 0);
                    c_od64[1] += 1;
                }
            } else {

            // ---- 1. Load & scale 64x64 strictly lower-triangular block B into v3_rows64[0..63] (ZERO A32 SRAM writes!) ----
            {
                int5 c_k = {col0, col0, h_kv, ch, 0};
                float64 uneg_base = z0, nbupos_base = z0, gc_loc = z0, nb_loc = z0;
                if (span_ok) {
                    uneg_base   = v_f32_ld_tnsr_b((int5){col0, h, ch, 6, 0}, in1);
                    nbupos_base = v_f32_ld_tnsr_b((int5){col0, h, ch, 7, 0}, in1);
                } else {
                    gc_loc = v_f32_ld_tnsr_b((int5){col0, h, ch, 0, 0}, in1);
                    nb_loc = -v_f32_ld_tnsr_b((int5){col0, h, ch, 1, 0}, in1);
                }
#pragma nounroll
                for (int dg = 0; dg < 4; ++dg) {
                    const int r_dg = dg << 4;
                    if ((d16_mask >> dg) & 1) {
                        c_k[1] += 16;
#pragma nounroll
                        for (int r = 0; r < 16; ++r) v3_rows64[r_dg + r] = z0;
                        continue;
                    }
                    int use_r1 = span_ok;
                    float64 uneg_f = uneg_base, nbupos_f = nbupos_base;
                    if (!span_ok) {
                        const int rb = col0 + (dg << 4);
                        const float g_b = s_f32_ld_g((__global__ float*)gen_addr((int5){rb,      h, ch, 0, 0}, in1));
                        const float g_e = s_f32_ld_g((__global__ float*)gen_addr((int5){rb + 15, h, ch, 0, 0}, in1));
                        const float d16 = g_b - g_e;
                        if (d16 <= 170.0f) {
                            const float64 mid = (float64)(g_b - (d16 > 168.0f ? 84.0f : 0.5f * d16));
                            const float64 gc_c = v_f32_max_b(gc_loc, (float64)g_e);
                            const float128 ep = v3_exp_any_x2((float128){gc_loc - mid, mid - gc_c});
                            nbupos_f = ep.v1 * nb_loc;
                            uneg_f   = ep.v2;
                            use_r1   = 1;
                        }
                    }
                    if (use_r1) {
                        const float64 nb_lo = v3_rep_dg_dyn(nbupos_f, dg);
                        const float64 nb_hi = v_f32_mov_group_b(nb_lo, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32());
#pragma nounroll
                        for (int q8 = 0; q8 < 8; ++q8) {
                            const int r = r_dg + (q8 << 1);
                            const float64 nb_g = (q8 < 4) ? nb_lo : nb_hi;
                            const int l0 = (q8 & 3) << 1;
                            const uchar256 m0 = (uchar256)(0x80u | l0), m1 = (uchar256)(0x81u | l0);
                            const float64 k0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c_k, in0), SW_LINEAR).v1; c_k[1] += 1;
                            const float64 k1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c_k, in0), SW_LINEAR).v1; c_k[1] += 1;
                            const float128 ku01 = v_f32_mul_x2_b((float128){k0, k1}, uneg_f, uneg_f);
                            const float64 s0 = v_f32_shuffle_b(nb_g, m0, 0, q4_undef_f32());
                            const float64 s1 = v_f32_shuffle_b(nb_g, m1, 0, q4_undef_f32());
                            const float128 p01 = v_f32_mul_x2_b(ku01, s0, s1);
                            v3_rows64[r + 0] = v_f32_mov_vb(z0, 0, p01.v1, v_u32_cmp_geq_b(u_lanes, (uint64)(r + 0)), 0);
                            v3_rows64[r + 1] = v_f32_mov_vb(z0, 0, p01.v2, v_u32_cmp_geq_b(u_lanes, (uint64)(r + 1)), 0);
                        }
                    } else {
                        const float64 gc_lo = v3_rep_dg_dyn(gc_loc, dg);
                        const float64 gc_hi = v_f32_mov_group_b(gc_lo, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32());
                        const float64 nb_lo = v3_rep_dg_dyn(nb_loc, dg);
                        const float64 nb_hi = v_f32_mov_group_b(nb_lo, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32());
#pragma nounroll
                        for (int q8 = 0; q8 < 8; ++q8) {
                            const int r = r_dg + (q8 << 1);
                            const float64 gc_g = (q8 < 4) ? gc_lo : gc_hi;
                            const float64 nb_g = (q8 < 4) ? nb_lo : nb_hi;
                            const int l0 = (q8 & 3) << 1;
                            const uchar256 m0 = (uchar256)(0x80u | l0), m1 = (uchar256)(0x81u | l0);
                            const float64 g0 = v_f32_shuffle_b(gc_g, m0, 0, q4_undef_f32());
                            const float64 g1 = v_f32_shuffle_b(gc_g, m1, 0, q4_undef_f32());
                            const float128 e01 = v3_exp_neg_x2((float128){v_f32_min_b(g0 - gc_loc, z0), v_f32_min_b(g1 - gc_loc, z0)});
                            const float64 s0 = v_f32_shuffle_b(nb_g, m0, 0, q4_undef_f32());
                            const float64 s1 = v_f32_shuffle_b(nb_g, m1, 0, q4_undef_f32());
                            const float64 k0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c_k, in0), SW_LINEAR).v1; c_k[1] += 1;
                            const float64 k1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c_k, in0), SW_LINEAR).v1; c_k[1] += 1;
                            const float128 m01 = v_f32_mul_x2_b(e01, s0, s1);
                            const float128 p01 = v_f32_mul_x2_b((float128){k0, k1}, m01.v1, m01.v2);
                            v3_rows64[r + 0] = v_f32_mov_vb(z0, 0, p01.v1, v_u32_cmp_geq_b(u_lanes, (uint64)(r + 0)), 0);
                            v3_rows64[r + 1] = v_f32_mov_vb(z0, 0, p01.v2, v_u32_cmp_geq_b(u_lanes, (uint64)(r + 1)), 0);
                        }
                    }
                }
            }

            // ---- 2. STEP A: Exact FP32 16x16 diagonal inverse -> D64 rows 0..15 + v3_d32e/o[0..15] ----
#pragma nounroll
            for (int r = 0; r < 16; ++r) {
                const float64 p01 = v_f32_mov_dual_group_all_b(v3_rows64[16 + r], DM_ALL_MASK, 0,1,2,3, MkWrA(0,3,0,0), v3_rows64[r]);
                const float64 p23 = v_f32_mov_dual_group_all_b(v3_rows64[48 + r], DM_ALL_MASK, 0,1,2,3, MkWrA(0,0,0,3), v3_rows64[32 + r]);
                v3_diag16[r]      = v_f32_mov_dual_group_all_b(p23,               DM_ALL_MASK, 0,1,2,3, MkWrA(0,0,3,3), p01);
            }
#pragma nounroll
            for (int row = 1; row < 16; ++row) {
                const float64 orig = v3_diag16[row];
                float128 acc0 = {orig, z0}, acc1 = z128;
                const int n_h = (row < 8) ? 1 : 2;
#pragma nounroll
                for (int h2 = 0; h2 < n_h; ++h2) {
                    const float64 src = (h2 == 0) ? orig : v_f32_mov_group_b(orig, DM_ALL_MASK, DM_SWAP_GRP, q4_undef_f32());
                    V3_TRIL_MAC8_X2_ARR(v3_diag16, src, h2 << 3, sh0, sh1, sh2, sh3, sh4, sh5, sh6, sh7);
                }
                const float128 s = v_f32_add_x2_b(acc0, acc1.v1, acc1.v2);
                v3_diag16[row] = s.v1 + s.v2;
            }
            bfloat128 o4_a = zb;
#pragma nounroll
            for (int r = 0; r < 16; ++r) {
                const float64 d = v_f32_mov_vb((float64)1.0f, 0, v3_diag16[r], v_u32_cmp_eq_b(u_mod16, (uint64)r), 0);
                v3_diag16[r] = d;
                v3_tmp16[r]  = v_f32_mov_dual_group_all_b(d, DM_ALL_MASK, 0,0,2,2, MkWrA(3,3,3,3), q4_undef_f32());
                const float64 d00_z = v_f32_mov_dual_group_all_b(d, DM_ALL_MASK, 0,0,0,0, MkWrA(3,0,0,0), z0);
                const float64 d22_z = v_f32_mov_dual_group_all_b(d, DM_ALL_MASK, 2,0,0,0, MkWrA(3,0,0,0), z0);
                const bfloat128 d00_bf = convert_float128_to_bfloat128((float128){d00_z, z0}, SW_LINEAR);
                const bfloat128 d22_bf = convert_float128_to_bfloat128((float128){d22_z, z0}, SW_LINEAR);
                v3_d32e_bf[r] = v_bf16_mov_dual_group_all_b(d00_bf, DM_ALL_MASK, 0,0,0,0, DM_ALL_DG, q4_undef_bf16());
                o4_a = v_bf16_mov_dual_group_all_b(o4_a,   DM_ALL_MASK, 1,2,3,0, MkWrA(3,3,3,0), o4_a);
                o4_a = v_bf16_mov_dual_group_all_b(d22_bf, DM_ALL_MASK, 0,0,0,0, MkWrA(0,0,0,3), o4_a);
                if ((r & 3) == 3) v3_d32o_bf4[r >> 2] = o4_a;
                v_bf16_st_tnsr(c_od64, out0, d00_bf, 0, !is_odd_q, 0);
                v_bf16_st_tnsr(c_od64, out1, d00_bf, 0,  is_odd_q, 0);
                c_od64[1] += 1;
            }

            // ---- 3-4. Unified STEP B (T_16 = B10 @ D_even) & STEP C (Off_16 = D_odd @ T_16 -> D64[16..31])! ----
#pragma nounroll
            for (int bc = 0; bc < 2; ++bc) {
#pragma nounroll
                for (int r4 = 0; r4 < 16; r4 += 4) {
                    float64 d0, d1, d2, d3, pa, pb;
                    if (bc == 0) {
                        const float64 b0 = v_f32_mov_dual_group_all_b(v3_rows64[48 + r4 + 0], DM_ALL_MASK, 0,0,2,2, MkWrA(0,0,3,0), v3_rows64[16 + r4 + 0]);
                        const float64 b1 = v_f32_mov_dual_group_all_b(v3_rows64[48 + r4 + 1], DM_ALL_MASK, 0,0,2,2, MkWrA(0,0,3,0), v3_rows64[16 + r4 + 1]);
                        const float64 b2 = v_f32_mov_dual_group_all_b(v3_rows64[48 + r4 + 2], DM_ALL_MASK, 0,0,2,2, MkWrA(0,0,3,0), v3_rows64[16 + r4 + 2]);
                        const float64 b3 = v_f32_mov_dual_group_all_b(v3_rows64[48 + r4 + 3], DM_ALL_MASK, 0,0,2,2, MkWrA(0,0,3,0), v3_rows64[16 + r4 + 3]);
                        pa = v_f32_mov_dual_group_all_b(b1, DM_ALL_MASK, 0,0,2,2, MkWrA(0,3,0,3), b0);
                        pb = v_f32_mov_dual_group_all_b(b3, DM_ALL_MASK, 0,0,2,2, MkWrA(0,3,0,3), b2);
                        d0 = d1 = d2 = d3 = z0;
                    } else {
                        d0 = v3_diag16[r4 + 0]; d1 = v3_diag16[r4 + 1];
                        d2 = v3_diag16[r4 + 2]; d3 = v3_diag16[r4 + 3];
                        pa = v_f32_mov_dual_group_all_b(d0, DM_ALL_MASK, 1,1,3,3, MkWrA(3,0,3,0), d1);
                        pb = v_f32_mov_dual_group_all_b(d2, DM_ALL_MASK, 1,1,3,3, MkWrA(3,0,3,0), d3);
                    }
                    float128 acc0a = z128, acc1a = z128, acc0b = z128, acc1b = z128;
                    const int n_h = (bc == 0 || r4 >= 8) ? 2 : 1;
                    const __local__ float64* rhs_bc = (bc == 0) ? v3_tmp16 : v3_rows64;
#pragma nounroll
                    for (int h2 = 0; h2 < n_h; ++h2) {
                        const float64 sa_ = v_f32_mov_group_b(pa, DM_ALL_MASK, DM_SWAP_GRP, pa, h2 != 0, 0);
                        const float64 sb_ = v_f32_mov_group_b(pb, DM_ALL_MASK, DM_SWAP_GRP, pb, h2 != 0, 0);
                        V3_TRIL_MAC8_2PAIR(rhs_bc, sa_, sb_, h2 << 3, sh0, sh1, sh2, sh3, sh4, sh5, sh6, sh7);
                    }
                    const float128 sa = v_f32_add_x2_b(acc0a, acc1a.v1, acc1a.v2);
                    const float128 sb = v_f32_add_x2_b(acc0b, acc1b.v1, acc1b.v2);
                    const float64 resa = sa.v1 + sa.v2, resb = sb.v1 + sb.v2;
                    if (bc == 0) {
                        v3_rows64[r4 + 0] = v_f32_mov_dual_group_all_b(resa, DM_ALL_MASK, 0,0,2,2, MkWrA(3,3,3,3), q4_undef_f32());
                        v3_rows64[r4 + 1] = v_f32_mov_dual_group_all_b(resa, DM_ALL_MASK, 1,1,3,3, MkWrA(3,3,3,3), q4_undef_f32());
                        v3_rows64[r4 + 2] = v_f32_mov_dual_group_all_b(resb, DM_ALL_MASK, 0,0,2,2, MkWrA(3,3,3,3), q4_undef_f32());
                        v3_rows64[r4 + 3] = v_f32_mov_dual_group_all_b(resb, DM_ALL_MASK, 1,1,3,3, MkWrA(3,3,3,3), q4_undef_f32());
                    } else {
                        bfloat128 o4_c = zb;
                        float64 off_cur = resa;
#pragma nounroll
                        for (int h4 = 0; h4 < 4; ++h4) {
                            if (h4 == 2) off_cur = resb;
                            const float64 dd    = (h4 == 0) ? d0 : ((h4 == 1) ? d1 : ((h4 == 2) ? d2 : d3));
                            const float64 off_e = v_f32_mov_dual_group_all_b(off_cur, DM_ALL_MASK, 0,0,0,0, MkWrA(3,0,0,0), dd);
                            const float64 d_z   = v_f32_mov_dual_group_all_b(off_e,   DM_ALL_MASK, 0,1,0,0, MkWrA(3,3,0,0), z0);
                            const float64 o_rhs = v_f32_mov_dual_group_all_b(dd,      DM_ALL_MASK, 0,3,0,0, MkWrA(0,3,0,0), z0);
                            const float64 o_z   = v_f32_mov_dual_group_all_b(off_cur, DM_ALL_MASK, 2,0,0,0, MkWrA(3,0,0,0), o_rhs);
                            off_cur = v_f32_mov_dual_group_all_b(off_cur, DM_ALL_MASK, 1,0,3,2, DM_ALL_DG, off_cur);
                            const bfloat128 b_ = convert_float128_to_bfloat128((float128){d_z, z0}, SW_LINEAR);
                            const bfloat128 ob = convert_float128_to_bfloat128((float128){o_z, z0}, SW_LINEAR);
                            v3_d32e_bf[16 + r4 + h4] = v_bf16_mov_dual_group_all_b(b_, DM_ALL_MASK, 0,0,0,0, DM_ALL_DG, q4_undef_bf16());
                            o4_c = v_bf16_mov_dual_group_all_b(o4_c, DM_ALL_MASK, 1,2,3,0, MkWrA(3,3,3,0), o4_c);
                            o4_c = v_bf16_mov_dual_group_all_b(ob,   DM_ALL_MASK, 0,0,0,0, MkWrA(0,0,0,3), o4_c);
                            v_bf16_st_tnsr(c_od64, out0, b_, 0, !is_odd_q, 0);
                            v_bf16_st_tnsr(c_od64, out1, b_, 0,  is_odd_q, 0);
                            c_od64[1] += 1;
                        }
                        v3_d32o_bf4[4 + (r4 >> 2)] = o4_c;
                    }
                }
            }

            // ---- 5. STEP D: 128-Lane BF16-MAC `v_bf16_mac_acc32_b` `32 -> 64` (4 rows/iter, 4-acc 0-NOP, matches MME dbl32!) ----
            {
                    // pass 0: T32 = A32 @ D32_e -> v3_t32_bf[0..31];
                    // pass 1: Off32 = D32_o @ T32 [unit lower-tri!] -> emit [Off32 | D32_o] -> D64 rows 32..63!
#pragma nounroll
                    for (int pass = 0; pass < 2; ++pass) {
                        const __local__ bfloat128* rhs_bf = (pass == 0) ? v3_d32e_bf : v3_t32_bf;
#pragma nounroll
                        for (int r4 = 0; r4 < 32; r4 += 4) {
                            bfloat128 lhs4;
                            if (pass == 0) {
                                const float64 a01 = v_f32_mov_dual_group_all_b(v3_rows64[32 + r4 + 1], DM_ALL_MASK, 0,0,0,1, MkWrA(0,0,3,3), v3_rows64[32 + r4 + 0]);
                                const float64 a23 = v_f32_mov_dual_group_all_b(v3_rows64[32 + r4 + 3], DM_ALL_MASK, 0,0,0,1, MkWrA(0,0,3,3), v3_rows64[32 + r4 + 2]);
                                lhs4 = convert_float128_to_bfloat128((float128){a01, a23}, SW_LINEAR);
                            } else {
                                lhs4 = v3_d32o_bf4[r4 >> 2];
                            }
                            const bfloat128 s_lo = v_bf16_mov_group_b(lhs4, DM_ALL_MASK, V3_GRP_BCAST0, lhs4);
                            const bfloat128 s_hi = v_bf16_mov_group_b(lhs4, DM_ALL_MASK, V3_GRP_BCAST1, lhs4);
                            float128 acc0 = z128, acc1 = z128, acc2 = z128, acc3 = z128;
                            const int n_k4 = (pass == 0) ? 8 : ((r4 >> 2) + 1);
                            uchar256 m0 = (uchar256)0x80u, m1 = (uchar256)0x81u, m2 = (uchar256)0x82u, m3 = (uchar256)0x83u;
#pragma nounroll
                            for (int k4 = 0; k4 < n_k4; ++k4) {
                                const bfloat128 s_src = (k4 < 4) ? s_lo : s_hi;
                                const int k0 = k4 << 2;
                                const bfloat128 b0 = v_bf16_shuffle_b(s_src, m0, 0, q4_undef_bf16()); m0 = (m0 + (uchar256)4u) & (uchar256)0x8fu;
                                const bfloat128 b1 = v_bf16_shuffle_b(s_src, m1, 0, q4_undef_bf16()); m1 = (m1 + (uchar256)4u) & (uchar256)0x8fu;
                                const bfloat128 b2 = v_bf16_shuffle_b(s_src, m2, 0, q4_undef_bf16()); m2 = (m2 + (uchar256)4u) & (uchar256)0x8fu;
                                const bfloat128 b3 = v_bf16_shuffle_b(s_src, m3, 0, q4_undef_bf16()); m3 = (m3 + (uchar256)4u) & (uchar256)0x8fu;
                                const bfloat128 r0 = rhs_bf[k0 + 0], r1 = rhs_bf[k0 + 1];
                                const bfloat128 r2 = rhs_bf[k0 + 2], r3 = rhs_bf[k0 + 3];
                                acc0 = v_bf16_mac_acc32_b(b0, r0, acc0, 0);
                                acc1 = v_bf16_mac_acc32_b(b1, r1, acc1, 0);
                                acc2 = v_bf16_mac_acc32_b(b2, r2, acc2, 0);
                                acc3 = v_bf16_mac_acc32_b(b3, r3, acc3, 0);
                            }
                            acc0 = v_f32_add_x2_b(acc0, acc1.v1, acc1.v2);
                            acc2 = v_f32_add_x2_b(acc2, acc3.v1, acc3.v2);
                            acc0 = v_f32_add_x2_b(acc0, acc2.v1, acc2.v2);
                            bfloat128 res4 = v_convert_f32_to_bf16_all_b(acc0);
#pragma nounroll
                            for (int k = 0; k < 4; ++k) {
                                if (pass == 0) {
                                    v3_t32_bf[r4 + k] = v_bf16_mov_dual_group_all_b(res4, DM_ALL_MASK, 0,0,0,0, DM_ALL_DG, q4_undef_bf16());
                                } else {
                                    const bfloat128 ok = v_bf16_mov_dual_group_all_b(lhs4, DM_ALL_MASK, 0,0,0,0, MkWrA(0,3,0,0),
                                                         v_bf16_mov_dual_group_all_b(res4, DM_ALL_MASK, 0,0,0,0, MkWrA(3,0,0,0), zb));
                                    v_bf16_st_tnsr(c_od64, out0, ok, 0, !is_odd_q, 0);
                                    v_bf16_st_tnsr(c_od64, out1, ok, 0,  is_odd_q, 0);
                                    c_od64[1] += 1;
                                    lhs4 = v_bf16_mov_dual_group_all_b(lhs4, DM_ALL_MASK, 1,2,3,0, DM_ALL_DG, lhs4);
                                }
                                res4 = v_bf16_mov_dual_group_all_b(res4, DM_ALL_MASK, 1,2,3,0, DM_ALL_DG, res4);
                            }
                        }
                    }
            }
            } // end if (!diag_q4)

            // ---- 6. STEP E: Emit A64 (out3, 32x64) & A128 (out4, 32x128) — Unified 3-Tier Pure-BF16 Engine! ----
            {
                const int a64_c0  = pair << 7;
                const int a64_r0  = a64_c0 + 64 + (is_odd_q ? 32 : 0);
                const int a128_r0 = 128 + (q << 5);
#pragma nounroll
                for (int part = 0; part < 2; ++part) {
                    const int c0_g    = (part == 0) ? a64_c0 : 0;
                    const int cmax_i  = (part == 0) ? (a64_c0 + 63) : 127;
                    const int r0_g    = (part == 0) ? a64_r0 : a128_r0;
                    const int hi_base = (part == 0) ? (a64_c0 + 64) : (128 + ((q >> 1) << 6));
                    int5 ck = {c0_g, r0_g, h_kv, ch, 0};
                    int5 co = {0, (part == 0) ? (is_odd_q ? 32 : 0) : (q << 5), (part == 0) ? b64 : b256, 0, 0};

                    int use_bf_r1 = span_ok, skip_zero = 0;
                    bfloat128 uneg_bf = zb, nbupos_bf = zb;
                    float g_cmax = 0.0f;
                    if (span_ok) {
                        const float64 u0 = v_f32_ld_tnsr_b((int5){c0_g, h, ch, 6, 0}, in1);
                        const float64 u1 = (part == 0) ? z0 : v_f32_ld_tnsr_b((int5){64, h, ch, 6, 0}, in1);
                        uneg_bf   = convert_float128_to_bfloat128((float128){u0, u1}, SW_LINEAR);
                        nbupos_bf = convert_float128_to_bfloat128((float128){v_f32_ld_tnsr_b((int5){hi_base, h, ch, 7, 0}, in1), z0}, SW_LINEAR);
                    } else {
                        const float g_rmin = s_f32_ld_g((__global__ float*)gen_addr((int5){r0_g,   h, ch, 0, 0}, in1));
                        g_cmax = s_f32_ld_g((__global__ float*)gen_addr((int5){cmax_i, h, ch, 0, 0}, in1));
                        if ((g_rmin - g_cmax) < -13.0f) {
                            skip_zero = 1;
                        } else {
                            const float g_rmax = s_f32_ld_g((__global__ float*)gen_addr((int5){r0_g + 31, h, ch, 0, 0}, in1));
                            const float d_r = g_rmin - g_rmax;
                            if (d_r <= 170.0f) {
                                const float64 mid = (float64)(g_rmin - (d_r > 168.0f ? 84.0f : 0.5f * d_r));
                                const float64 gc0 = v_f32_ld_tnsr_b((int5){c0_g, h, ch, 0, 0}, in1);
                                const float64 gc1 = (part == 0) ? gc0 : v_f32_ld_tnsr_b((int5){64, h, ch, 0, 0}, in1);
                                const float64 gc_hi = v_f32_ld_tnsr_b((int5){hi_base, h, ch, 0, 0}, in1);
                                const float64 nb_f  = -v_f32_ld_tnsr_b((int5){hi_base, h, ch, 1, 0}, in1);
                                float128 un_l = z128, up_l = z128;
#pragma nounroll
                                for (int ei = 0; ei < 2; ++ei) {
                                    const float128 ex = v3_exp_any_x2((ei == 0) ? (float128){mid - gc0, mid - gc1} : (float128){gc_hi - mid, z0});
                                    if (ei == 0) un_l = ex; else up_l = ex;
                                }
                                uneg_bf   = convert_float128_to_bfloat128((float128){un_l.v1, (part == 0) ? z0 : un_l.v2}, SW_LINEAR);
                                nbupos_bf = convert_float128_to_bfloat128((float128){up_l.v1 * nb_f, z0}, SW_LINEAR);
                                use_bf_r1 = 1;
                            }
                        }
                    }

                    if (use_bf_r1) {
#pragma nounroll
                        for (int h2 = 0; h2 < 2; ++h2) {
                            const bfloat128 nb_g = v3_bf16_bcast64_16(nbupos_bf, is_odd_q, h2);
                            uchar256 m0 = (uchar256)0x80u, m1 = (uchar256)0x81u;
#pragma nounroll
                            for (int q8 = 0; q8 < 8; ++q8) {
                                const bfloat128 s0 = v_bf16_shuffle_b(nb_g, m0, 0, q4_undef_bf16()); m0 += (uchar256)2u;
                                const bfloat128 s1 = v_bf16_shuffle_b(nb_g, m1, 0, q4_undef_bf16()); m1 += (uchar256)2u;
                                const bfloat128 k0 = v_bf16_ld_tnsr_b(ck, in0); ck[1] += 1;
                                const bfloat128 k1 = v_bf16_ld_tnsr_b(ck, in0); ck[1] += 1;
                                const bfloat128 y0 = v_bf16_mul_b(k0, v_bf16_mul_b(uneg_bf, s0));
                                const bfloat128 y1 = v_bf16_mul_b(k1, v_bf16_mul_b(uneg_bf, s1));
                                v_bf16_st_tnsr(co, out3, y0, 0, part == 0, 0); v_bf16_st_tnsr(co, out4, y0, 0, part != 0, 0); co[1] += 1;
                                v_bf16_st_tnsr(co, out3, y1, 0, part == 0, 0); v_bf16_st_tnsr(co, out4, y1, 0, part != 0, 0); co[1] += 1;
                            }
                        }
                    } else {
                        int n_nz = 0;
                        float64 gc0 = z0, gc1 = z0, gc_hi = z0, nb_f = z0;
                        if (!skip_zero) {
                            const float g_r4  = s_f32_ld_g((__global__ float*)gen_addr((int5){r0_g + 4,  h, ch, 0, 0}, in1));
                            const float g_r16 = s_f32_ld_g((__global__ float*)gen_addr((int5){r0_g + 16, h, ch, 0, 0}, in1));
                            n_nz = ((g_r4 - g_cmax) < -13.0f) ? 4 : (((g_r16 - g_cmax) < -13.0f) ? 16 : 32);
                            gc0   = v_f32_ld_tnsr_b((int5){c0_g,    h, ch, 0, 0}, in1);
                            gc1   = (part == 0) ? gc0 : v_f32_ld_tnsr_b((int5){64, h, ch, 0, 0}, in1);
                            gc_hi = v_f32_ld_tnsr_b((int5){hi_base, h, ch, 0, 0}, in1);
                            nb_f  = -v_f32_ld_tnsr_b((int5){hi_base, h, ch, 1, 0}, in1);
                        }
#pragma nounroll
                        for (int h2 = 0; h2 < 2; ++h2) {
                            const int rem_nz = n_nz - (h2 << 4);
                            const int r_lim  = (rem_nz <= 0) ? 0 : ((rem_nz > 16) ? 16 : rem_nz);
                            const float64 gc_g = v3_rep_dg_dyn(gc_hi, (is_odd_q << 1) | h2);
                            const float64 nb_g = v3_rep_dg_dyn(nb_f,  (is_odd_q << 1) | h2);
#pragma nounroll
                            for (int r = 0; r < r_lim; ++r) {
                                const int db = 0x80 | ((r & 8) << 2) | (r & 7);
                                const float64 g0 = v_f32_shuffle_b(gc_g, (uchar256)db, 0, q4_undef_f32());
                                const float128 e0 = v3_exp_neg_x2((float128){v_f32_min_b(g0 - gc0, z0), v_f32_min_b(g0 - gc1, z0)});
                                const float64 s0 = v_f32_shuffle_b(nb_g, (uchar256)db, 0, q4_undef_f32());
                                const float128 k0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(ck, in0), SW_LINEAR); ck[1] += 1;
                                const float128 m0 = v_f32_mul_x2_b(e0, s0, s0);
                                const float128 y0 = v_f32_mul_x2_b(k0, m0.v1, m0.v2);
                                const bfloat128 yb = convert_float128_to_bfloat128(y0, SW_LINEAR);
                                v_bf16_st_tnsr(co, out3, yb, 0, part == 0, 0);
                                v_bf16_st_tnsr(co, out4, yb, 0, part != 0, 0);
                                co[1] += 1;
                            }
#pragma nounroll
                            for (int r = r_lim; r < 16; ++r) {
                                v_bf16_st_tnsr(co, out3, zb, 0, part == 0, 0);
                                v_bf16_st_tnsr(co, out4, zb, 0, part != 0, 0);
                                co[1] += 1;
                            }
                        }
                    }
                }
            }
        }
        return;
    }
#endif

// =====================================================================================================
// MODE 2: `pack_prep_v3` — sub=0 (pack128), sub=1 (pack256), sub=2 (prep_qkd_ch 3-Tier!), sub=3 (pack64)
// =====================================================================================================
#if (Q4_GDNV3_MODE_MASK & 0x04)
    if (mode == 2) {
        const int sub         = (flags >> 3) & 3;
        const int half_sel    = (flags >> 5) & 3; // 0=full (compat), 1=hlf0 only, 2=hlf1 only
        const int batched_seq = Q4_GDNV3_C128 ? ((flags >> 11) & 1) : 0;
        const float64 zf      = 0.0f;
        const bfloat128 zb    = (bfloat128)0.0bf;

        if (sub == 3) {
            // pack64:
            //   half_sel=0,1,2: legacy split in0=D32_e, in1=D32_o, in2=Off32 -> out0=D64_e, out1=D64_o
            //   half_sel=3: ZERO-COPY IN-PLACE LO-ONLY (grid=256 or 64*N, wait=-1 right after tril32!):
            //     in0=D32_e, in1=D32_o [32,32,B] -> out0=D64 [64,64,B] (TL=D32_e, TR=0, BR=D32_o; BL written directly by MME dbl32_out64!)
            if (half_sel == 3) {
                for (int item = start[1]; item < end[1]; ++item) {
                    const int b32 = Q4_GDNV3_C128
                        ? (((item >> 6) << 6) | (((((item >> 1) & 31) * 7) & 31) << 1) | (item & 1))
                        : (((item >> 7) << 7) | (((((item >> 1) & 31) * 7) & 31) << 2) | (((item >> 6) & 1) << 1) | (item & 1));
                    int5 ci = {0, 0, b32, 0, 0};
                    int5 co_lo = {0, 0, b32, 0, 0};
                    int5 co_br = {32, 32, b32, 0, 0};
#pragma nounroll
                    for (int r = 0; r < 32; r += 2) {
                        const bfloat128 d0 = v_bf16_mov_dual_group_all_b(zb, DM_ALL_MASK, 0,0,0,0, MkWrA(0,3,0,0), v_bf16_ld_tnsr_b(ci, in0));
                        const bfloat128 u0 = v_bf16_ld_tnsr_b(ci, in1); ci[1] += 1;
                        const bfloat128 d1 = v_bf16_mov_dual_group_all_b(zb, DM_ALL_MASK, 0,0,0,0, MkWrA(0,3,0,0), v_bf16_ld_tnsr_b(ci, in0));
                        const bfloat128 u1 = v_bf16_ld_tnsr_b(ci, in1); ci[1] += 1;
                        v_bf16_st_tnsr(co_lo, out0, d0); co_lo[1] += 1; v_bf16_st_tnsr(co_br, out0, u0); co_br[1] += 1;
                        v_bf16_st_tnsr(co_lo, out0, d1); co_lo[1] += 1; v_bf16_st_tnsr(co_br, out0, u1); co_br[1] += 1;
                    }
                }
                return;
            }
            for (int item = start[1]; item < end[1]; ++item) {
                const int b32 = (half_sel == 0) ? (item >> 1)
                              : (((item >> 7) << 7) | (((((item >> 1) & 31) * 7) & 31) << 2) | (((item >> 6) & 1) << 1) | (item & 1));
                const int hlf = (half_sel == 0) ? (item & 1) : (half_sel - 1);
                const int b64 = b32 >> 1;
                const int odd = b32 & 1;
                int5 ci = {0, 0, b32, 0, 0};
                int5 co = {0, hlf << 5, b64, 0, 0};
#pragma nounroll
                for (int r = 0; r < 32; ++r) {
                    const bfloat128 a0 = hlf ? v_bf16_ld_tnsr_b(ci, in2) : v_bf16_ld_tnsr_b(ci, in0);
                    const bfloat128 b0 = hlf ? v_bf16_ld_tnsr_b(ci, in1) : zb;
                    ci[1] += 1;
                    const bfloat128 r0 = v_bf16_mov_dual_group_all_b(b0, DM_ALL_MASK, 0,0,0,0, MkWrA(0,3,0,0), a0);
                    v_bf16_st_tnsr(co, out0, r0, 0, odd == 0, 0); v_bf16_st_tnsr(co, out1, r0, 0, odd != 0, 0); co[1] += 1;
                }
            }
            return;
        }

        if (sub == 0) {
            // pack128:
            //   half_sel=3: ZERO-COPY IN-PLACE LO-ONLY (grid=128, hidden behind dbl64_a!):
            //     in0=D64 [64,64,256] (2*b64=even, 2*b64+1=odd) -> out0=D128 [128,128,128] (TL=even, TR=0, BR=odd; BL written directly by MME dbl64_out128!)
            if (half_sel == 3) {
                for (int item = start[1]; item < end[1]; ++item) {
                    const int b64 = item;
                    int5 cie = {0, 0, (b64 << 1),     0, 0};
                    int5 cio = {0, 0, (b64 << 1) | 1, 0, 0};
                    int5 co_lo = {0,  0,  b64, 0, 0};
                    int5 co_br = {64, 64, b64, 0, 0};
#pragma nounroll
                    for (int r = 0; r < 64; r += 2) {
                        const bfloat128 d0 = v_bf16_mov_dual_group_all_b(zb, DM_ALL_MASK, 0,1,0,1, MkWrA(0,0,3,3), v_bf16_ld_tnsr_b(cie, in0)); cie[1] += 1;
                        const bfloat128 u0 = v_bf16_ld_tnsr_b(cio, in0); cio[1] += 1;
                        const bfloat128 d1 = v_bf16_mov_dual_group_all_b(zb, DM_ALL_MASK, 0,1,0,1, MkWrA(0,0,3,3), v_bf16_ld_tnsr_b(cie, in0)); cie[1] += 1;
                        const bfloat128 u1 = v_bf16_ld_tnsr_b(cio, in0); cio[1] += 1;
                        v_bf16_st_tnsr(co_lo, out0, d0); co_lo[1] += 1; v_bf16_st_tnsr(co_br, out0, u0); co_br[1] += 1;
                        v_bf16_st_tnsr(co_lo, out0, d1); co_lo[1] += 1; v_bf16_st_tnsr(co_br, out0, u1); co_br[1] += 1;
                    }
                }
                return;
            }
            for (int item = start[1]; item < end[1]; ++item) {
                if (half_sel == 1 && (item & 1)) continue;
                const int b64  = (half_sel == 0) ? (item >> 1)
                               : (half_sel == 1) ? (((item >> 7) << 6) | (((((item >> 1) & 31) * 7) & 31) << 1) | ((item >> 6) & 1))
                                                 : item;
                const int hlf  = (half_sel == 0) ? (item & 1)  : (half_sel - 1);
                const int b256 = b64 >> 1;
                const int pair = b64 & 1;
                int5 ci = {0, 0, b64, 0, 0};
                int5 co = {0, hlf << 6, b256, 0, 0};
#pragma nounroll
                for (int r = 0; r < 64; ++r) {
                    const bfloat128 a0 = hlf ? v_bf16_ld_tnsr_b(ci, in2) : v_bf16_ld_tnsr_b(ci, in0);
                    const bfloat128 b0 = hlf ? v_bf16_ld_tnsr_b(ci, in1) : zb;
                    ci[1] += 1;
                    const bfloat128 r0 = v_bf16_mov_dual_group_all_b(b0, DM_ALL_MASK, 0,1,0,1, MkWrA(0,0,3,3), a0);
                    v_bf16_st_tnsr(co, out0, r0, 0, pair == 0, 0); v_bf16_st_tnsr(co, out1, r0, 0, pair != 0, 0); co[1] += 1;
                }
            }
            return;
        }

        if (sub == 1) {
            // pack256:
            //   half_sel=3: ZERO-COPY IN-PLACE LO-ONLY (grid=256, runs in parallel with dbl128_b_out256 on disjoint 256B halves!):
            //     in0=D128 [128,128,128] (2*b256=even, 2*b256+1=odd) -> out0=L_inv [256,256,64] (TL=even, TR=0, BR=odd; BL written directly by MME!)
            if (half_sel == 3) {
                for (int item = start[1]; item < end[1]; ++item) {
                    const int b256 = item >> 2;
                    const int r0   = (item & 3) << 5;
                    int5 cie = {0,   r0,       (b256 << 1),     0, 0};
                    int5 cio = {0,   r0,       (b256 << 1) | 1, 0, 0};
                    int5 co0 = {0,   r0,       b256, 0, 0};
                    int5 co1 = {128, r0,       b256, 0, 0};
                    int5 cob = {128, 128 + r0, b256, 0, 0};
#pragma nounroll
                    for (int r = 0; r < 32; r += 2) {
                        const bfloat128 d0 = v_bf16_ld_tnsr_b(cie, in0); cie[1] += 1;
                        const bfloat128 u0 = v_bf16_ld_tnsr_b(cio, in0); cio[1] += 1;
                        const bfloat128 d1 = v_bf16_ld_tnsr_b(cie, in0); cie[1] += 1;
                        const bfloat128 u1 = v_bf16_ld_tnsr_b(cio, in0); cio[1] += 1;
                        v_bf16_st_tnsr(co0, out0, d0); co0[1] += 1; v_bf16_st_tnsr(co1, out0, zb); co1[1] += 1; v_bf16_st_tnsr(cob, out0, u0); cob[1] += 1;
                        v_bf16_st_tnsr(co0, out0, d1); co0[1] += 1; v_bf16_st_tnsr(co1, out0, zb); co1[1] += 1; v_bf16_st_tnsr(cob, out0, u1); cob[1] += 1;
                    }
                }
                return;
            }
            for (int item = start[1]; item < end[1]; ++item) {
                const int b256  = (half_sel == 0) ? (item >> 3) : (item >> 2);
                const int is_hi = (half_sel == 0) ? ((item >> 2) & 1) : (half_sel - 1);
                const int r0    = (item & 3) << 5;
                int5 ci  = {0,   r0,                b256, 0, 0};
                int5 co0 = {0,   (is_hi << 7) + r0, b256, 0, 0};
                int5 co1 = {128, (is_hi << 7) + r0, b256, 0, 0};
#pragma nounroll
                for (int r = 0; r < 32; ++r) {
                    const bfloat128 v0 = is_hi ? v_bf16_ld_tnsr_b(ci, in2) : v_bf16_ld_tnsr_b(ci, in0);
                    const bfloat128 v1 = is_hi ? v_bf16_ld_tnsr_b(ci, in1) : zb;
                    ci[1] += 1;
                    v_bf16_st_tnsr(co0, out0, v0); v_bf16_st_tnsr(co1, out0, v1); co0[1] += 1; co1[1] += 1;
                }
            }
            return;
        }

        if (sub == 2) {
            // prep_qkd_ch: Compact 128-lane BF16 + 3-TIER ZERO-REGRESSION REAL-WEIGHT FAST-DECAY ENGINE!
            const ushort128 u16_lid = read_lane_id_2b_b();

            const int item_off = (half_sel == 2) ? 128 : 0;
            int prev_hc = -1, span_ok = 0, diag_only = 0;
            bfloat128 un01_bf = zb, un23_bf = zb;
            for (int raw_item = start[1]; raw_item < end[1]; ++raw_item) {
                const int item    = item_off + raw_item;
                const int ch      = batched_seq ? (item >> 7) : param_n;
                const int loc     = batched_seq ? (item & 127) : item;
                // 2-stripe-per-head coprime grouping: 1 light + 1 heavy per head (2x prev_h cache + 2x less tail clumping!)
                const int blk     = loc >> 7;                        // 0 or 1
                const int sub2_hi = (loc >> 6) & 1;                  // 0 or 1
                const int h       = (((loc >> 1) & 31) * 7) & 31;    // 0..31 coprime-permuted
                const int heavy   = loc & 1;                         // alternates light/heavy!
                const int s       = Q4_GDNV3_C128 ? ((heavy << 1) | sub2_hi) : ((heavy << 2) | (blk << 1) | sub2_hi);
                const int h_kv = h >> 1;
                const int h_out = batched_seq ? ((ch << 5) | h) : h;
                const int r0   = s << 5;        // 0..96 (C=128) or 0..224 (C=256)
                const int q_r  = s >> 1;        // 0..1 (C=128) or 0..3 (C=256)
                const int dg_s = s & 1;         // 0 or 1 (which 32-tok DG inside 64-tok BF16 vec!)
                const int hc_key = (ch << 5) | h;
                if (hc_key != prev_hc) {
                    prev_hc   = hc_key;
                    span_ok   = (s_i32_ld_g((__global__ int*)gen_addr((int5){1, h, ch, 0, 0}, in2)) != 0);
                    diag_only = (!span_ok) && (s_i32_ld_g((__global__ int*)gen_addr((int5){2, h, ch, 0, 0}, in2)) != 0);
                    if (span_ok) {
                        un01_bf = convert_float128_to_bfloat128((float128){
                            v_f32_ld_tnsr_b((int5){0,   h, ch, 6, 0}, in1),
                            v_f32_ld_tnsr_b((int5){64,  h, ch, 6, 0}, in1)}, SW_LINEAR);
                        if (!Q4_GDNV3_C128) {
                            un23_bf = convert_float128_to_bfloat128((float128){
                                v_f32_ld_tnsr_b((int5){128, h, ch, 6, 0}, in1),
                                v_f32_ld_tnsr_b((int5){192, h, ch, 6, 0}, in1)}, SW_LINEAR);
                        }
                    }
                }

                int5 ci0 = {0,   r0, h_kv,  ch, 0}, ci1 = {128, r0, h_kv,  ch, 0};
                int5 co0 = {0,   r0, h_out, 0,  0}, co1 = {128, r0, h_out, 0,  0};

                if (diag_only) {
                    // Ultra-fast exact diagonal-only path (all g[t] < -20 -> 0 off-diag, exact QKT[r,r] on diag!)
                    int5 ci_c = (s < 4) ? ci0 : ci1;
                    int5 co_c = (s < 4) ? co0 : co1;
                    int5 co_z = (s < 4) ? co1 : co0;
                    const int tr_b = (s < 4) ? r0 : (r0 - 128);
#pragma nounroll
                    for (int r = 0; r < 32; ++r) {
                        const bfloat128 k0 = v_bf16_ld_tnsr_b(ci_c, in0); ci_c[1] += 1;
                        v_bf16_st_tnsr(co_c, out0, v_bf16_mov_vb(zb, 0, k0, v_u16_cmp_neq_b(u16_lid, (unsigned short)(tr_b + r)), 0));
                        if (!Q4_GDNV3_C128) { v_bf16_st_tnsr(co_z, out0, zb); co_z[1] += 1; }
                        co_c[1] += 1;
                    }
                    continue;
                }

                if (span_ok) {
                    const bfloat128 up_bf = convert_float128_to_bfloat128((float128){
                        v_f32_ld_tnsr_b((int5){q_r << 6, h, ch, 5, 0}, in1), zf}, SW_LINEAR);
                    if (s < 4) {
#pragma nounroll
                        for (int h2 = 0; h2 < 2; ++h2) {
                            const bfloat128 up_g = v3_bf16_bcast64_16(up_bf, dg_s, h2);
                            const int tr_h = r0 + (h2 << 4);
                            uchar256 m0 = (uchar256)0x80u, m1 = (uchar256)0x81u, m2 = (uchar256)0x82u, m3 = (uchar256)0x83u;
#pragma nounroll
                            for (int q4 = 0; q4 < 4; ++q4) {
                                const int tr = tr_h + (q4 << 2);
                                const bfloat128 k0 = v_bf16_ld_tnsr_b(ci0, in0); ci0[1] += 1;
                                const bfloat128 k1 = v_bf16_ld_tnsr_b(ci0, in0); ci0[1] += 1;
                                const bfloat128 k2 = v_bf16_ld_tnsr_b(ci0, in0); ci0[1] += 1;
                                const bfloat128 k3 = v_bf16_ld_tnsr_b(ci0, in0); ci0[1] += 1;
                                const bfloat128 ku0 = v_bf16_mul_b(k0, un01_bf);
                                const bfloat128 ku1 = v_bf16_mul_b(k1, un01_bf);
                                const bfloat128 ku2 = v_bf16_mul_b(k2, un01_bf);
                                const bfloat128 ku3 = v_bf16_mul_b(k3, un01_bf);
                                const bfloat128 u0 = v_bf16_shuffle_b(up_g, m0, 0, q4_undef_bf16());
                                const bfloat128 u1 = v_bf16_shuffle_b(up_g, m1, 0, q4_undef_bf16());
                                const bfloat128 u2 = v_bf16_shuffle_b(up_g, m2, 0, q4_undef_bf16());
                                const bfloat128 u3 = v_bf16_shuffle_b(up_g, m3, 0, q4_undef_bf16());
                                m0 += (uchar256)4u; m1 += (uchar256)4u; m2 += (uchar256)4u; m3 += (uchar256)4u;
                                const bfloat128 q0 = v_bf16_mul_b(ku0, u0);
                                const bfloat128 q1 = v_bf16_mul_b(ku1, u1);
                                const bfloat128 q2 = v_bf16_mul_b(ku2, u2);
                                const bfloat128 q3 = v_bf16_mul_b(ku3, u3);
                                v_bf16_st_tnsr(co0, out0, v_bf16_mov_vb(zb, 0, q0, v_u16_cmp_grt_b(u16_lid, (unsigned short)(tr + 0)), 0)); co0[1] += 1;
                                v_bf16_st_tnsr(co0, out0, v_bf16_mov_vb(zb, 0, q1, v_u16_cmp_grt_b(u16_lid, (unsigned short)(tr + 1)), 0)); co0[1] += 1;
                                v_bf16_st_tnsr(co0, out0, v_bf16_mov_vb(zb, 0, q2, v_u16_cmp_grt_b(u16_lid, (unsigned short)(tr + 2)), 0)); co0[1] += 1;
                                v_bf16_st_tnsr(co0, out0, v_bf16_mov_vb(zb, 0, q3, v_u16_cmp_grt_b(u16_lid, (unsigned short)(tr + 3)), 0)); co0[1] += 1;
                                if (!Q4_GDNV3_C128) {
                                    v_bf16_st_tnsr(co1, out0, zb); co1[1] += 1;
                                    v_bf16_st_tnsr(co1, out0, zb); co1[1] += 1;
                                    v_bf16_st_tnsr(co1, out0, zb); co1[1] += 1;
                                    v_bf16_st_tnsr(co1, out0, zb); co1[1] += 1;
                                }
                            }
                        }
                    } else {
#pragma nounroll
                        for (int h2 = 0; h2 < 2; ++h2) {
                            const bfloat128 up_g = v3_bf16_bcast64_16(up_bf, dg_s, h2);
                            const int tr_h = (r0 - 128) + (h2 << 4);
                            uchar256 m0 = (uchar256)0x80u, m1 = (uchar256)0x81u, m2 = (uchar256)0x82u, m3 = (uchar256)0x83u;
#pragma nounroll
                            for (int q4 = 0; q4 < 4; ++q4) {
                                const int tr = tr_h + (q4 << 2);
                                const bfloat128 u0 = v_bf16_shuffle_b(up_g, m0, 0, q4_undef_bf16());
                                const bfloat128 u1 = v_bf16_shuffle_b(up_g, m1, 0, q4_undef_bf16());
                                const bfloat128 u2 = v_bf16_shuffle_b(up_g, m2, 0, q4_undef_bf16());
                                const bfloat128 u3 = v_bf16_shuffle_b(up_g, m3, 0, q4_undef_bf16());
                                m0 += (uchar256)4u; m1 += (uchar256)4u; m2 += (uchar256)4u; m3 += (uchar256)4u;
                                const bfloat128 k0 = v_bf16_ld_tnsr_b(ci0, in0); ci0[1] += 1;
                                const bfloat128 k1 = v_bf16_ld_tnsr_b(ci0, in0); ci0[1] += 1;
                                const bfloat128 k2 = v_bf16_ld_tnsr_b(ci0, in0); ci0[1] += 1;
                                const bfloat128 k3 = v_bf16_ld_tnsr_b(ci0, in0); ci0[1] += 1;
                                v_bf16_st_tnsr(co0, out0, v_bf16_mul_b(v_bf16_mul_b(k0, un01_bf), u0)); co0[1] += 1;
                                v_bf16_st_tnsr(co0, out0, v_bf16_mul_b(v_bf16_mul_b(k1, un01_bf), u1)); co0[1] += 1;
                                v_bf16_st_tnsr(co0, out0, v_bf16_mul_b(v_bf16_mul_b(k2, un01_bf), u2)); co0[1] += 1;
                                v_bf16_st_tnsr(co0, out0, v_bf16_mul_b(v_bf16_mul_b(k3, un01_bf), u3)); co0[1] += 1;
                                const bfloat128 j0 = v_bf16_ld_tnsr_b(ci1, in0); ci1[1] += 1;
                                const bfloat128 j1 = v_bf16_ld_tnsr_b(ci1, in0); ci1[1] += 1;
                                const bfloat128 j2 = v_bf16_ld_tnsr_b(ci1, in0); ci1[1] += 1;
                                const bfloat128 j3 = v_bf16_ld_tnsr_b(ci1, in0); ci1[1] += 1;
                                const bfloat128 h0 = v_bf16_mul_b(v_bf16_mul_b(j0, un23_bf), u0);
                                const bfloat128 h1 = v_bf16_mul_b(v_bf16_mul_b(j1, un23_bf), u1);
                                const bfloat128 h2v = v_bf16_mul_b(v_bf16_mul_b(j2, un23_bf), u2);
                                const bfloat128 h3 = v_bf16_mul_b(v_bf16_mul_b(j3, un23_bf), u3);
                                v_bf16_st_tnsr(co1, out0, v_bf16_mov_vb(zb, 0, h0,  v_u16_cmp_grt_b(u16_lid, (unsigned short)(tr + 0)), 0)); co1[1] += 1;
                                v_bf16_st_tnsr(co1, out0, v_bf16_mov_vb(zb, 0, h1,  v_u16_cmp_grt_b(u16_lid, (unsigned short)(tr + 1)), 0)); co1[1] += 1;
                                v_bf16_st_tnsr(co1, out0, v_bf16_mov_vb(zb, 0, h2v, v_u16_cmp_grt_b(u16_lid, (unsigned short)(tr + 2)), 0)); co1[1] += 1;
                                v_bf16_st_tnsr(co1, out0, v_bf16_mov_vb(zb, 0, h3,  v_u16_cmp_grt_b(u16_lid, (unsigned short)(tr + 3)), 0)); co1[1] += 1;
                            }
                        }
                    }
                } else {
                    // ZERO-REGRESSION Fast-Decay Engine: Tier 1 zero-skip + 4-row-interleaved V3_EXP_NEG_BF16_4 (0 NOPs, 0 s_f32_ld_g in loop!)
                    const float g_rmin = s_f32_ld_g((__global__ float*)gen_addr((int5){r0, h, ch, 0, 0}, in1));
                    const float64 gc_r = v_f32_ld_tnsr_b((int5){q_r << 6, h, ch, 0, 0}, in1);
                    if (s < 4 && !Q4_GDNV3_C128) {
#pragma nounroll
                        for (int r = 0; r < 32; ++r) { v_bf16_st_tnsr(co1, out0, zb); co1[1] += 1; }
                    }
                    const int h_start = (s < 4) ? 1 : 0;
#pragma nounroll
                    for (int hf = h_start; hf < 2; ++hf) {
                        const int is_causal = (hf == 1);
                        const int cb   = (s < 4 || hf == 0) ? 0 : 128;
                        int5 ci_h      = (s < 4 || hf == 0) ? ci0 : ci1;
                        int5 co_h      = (s < 4 || hf == 0) ? co0 : co1;
                        const int tr_b = (s < 4) ? r0 : (r0 - 128);
                        float g_c127 = 0.0f;
                        if (!is_causal) {
                            g_c127 = s_f32_ld_g((__global__ float*)gen_addr((int5){127, h, ch, 0, 0}, in1));
                            if ((g_rmin - g_c127) < -13.0f) {
                                // Tier 1: skips >90% of off-diag left halves in ~32 cycles!
#pragma nounroll
                                for (int r = 0; r < 32; ++r) { v_bf16_st_tnsr(co_h, out0, zb); co_h[1] += 1; }
                                continue;
                            }
                        }
                        const float64 gca = v_f32_ld_tnsr_b((int5){cb,      h, ch, 0, 0}, in1);
                        const float64 gcb = v_f32_ld_tnsr_b((int5){cb + 64, h, ch, 0, 0}, in1);
                        const float g_rmax = s_f32_ld_g((__global__ float*)gen_addr((int5){r0 + 31, h, ch, 0, 0}, in1));
                        const int ok_32 = ((g_rmin - g_rmax) <= 170.0f);
                        bfloat128 un_bf_c = zb, up_bf_c = zb;
                        int have_32 = 0;
                        // Wave 6: Per-16-Row diag16 skip + 32-Row-first / Per-16-Row Tier 2 (<=170) + Tier 3!
#pragma nounroll
                        for (int h2 = 0; h2 < 2; ++h2) {
                            const int r0_h = r0 + (h2 << 4);
                            const int tr_h = tr_b + (h2 << 4);
                            const int is_d16 = (!ok_32) && (s_i32_ld_g((__global__ int*)gen_addr((int5){(((dg_s << 1) | h2) << 4) | (4 + q_r), h, ch, 0, 0}, in2)) != 0);
                            if (is_d16) {
#pragma nounroll
                                for (int r = 0; r < 16; ++r) {
                                    bfloat128 vv = zb;
                                    if (is_causal) {
                                        const bfloat128 k0 = v_bf16_ld_tnsr_b(ci_h, in0);
                                        vv = v_bf16_mov_vb(zb, 0, k0, v_u16_cmp_neq_b(u16_lid, (unsigned short)(tr_h + r)), 0);
                                    }
                                    ci_h[1] += 1;
                                    v_bf16_st_tnsr(co_h, out0, vv); co_h[1] += 1;
                                }
                                continue;
                            }
                            const float g_b16 = ok_32 ? g_rmin : s_f32_ld_g((__global__ float*)gen_addr((int5){r0_h,      h, ch, 0, 0}, in1));
                            const float g_e16 = ok_32 ? g_rmax : s_f32_ld_g((__global__ float*)gen_addr((int5){r0_h + 15, h, ch, 0, 0}, in1));
                            if (!is_causal && !ok_32 && (g_b16 - g_c127) < -13.0f) {
#pragma nounroll
                                for (int r = 0; r < 16; ++r) { v_bf16_st_tnsr(co_h, out0, zb); co_h[1] += 1; ci_h[1] += 1; }
                                continue;
                            }
                            const float d16 = g_b16 - g_e16;
                            if (d16 <= 170.0f) {
                                if (!have_32) {
                                    const float64 mid_l = (float64)(g_b16 - (d16 > 168.0f ? 84.0f : 0.5f * d16));
                                    const float64 gca_c = is_causal ? v_f32_max_b(gca, (float64)g_e16) : gca;
                                    const float64 gcb_c = is_causal ? v_f32_max_b(gcb, (float64)g_e16) : gcb;
                                    const float128 un_l = v3_exp_any_x2((float128){mid_l - gca_c, mid_l - gcb_c});
                                    const float128 up_l = v3_exp_any_x2((float128){gc_r - mid_l, zf});
                                    un_bf_c = convert_float128_to_bfloat128(un_l, SW_LINEAR);
                                    up_bf_c = convert_float128_to_bfloat128((float128){up_l.v1, zf}, SW_LINEAR);
                                    if (ok_32) have_32 = 1;
                                }
                                const bfloat128 un_bf = un_bf_c;
                                const bfloat128 up_g = v3_bf16_bcast64_16(up_bf_c, dg_s, h2);
                                uchar256 m0 = (uchar256)0x80u, m1 = (uchar256)0x81u, m2 = (uchar256)0x82u, m3 = (uchar256)0x83u;
#pragma nounroll
                                for (int q4 = 0; q4 < 4; ++q4) {
                                    const int tr = tr_h + (q4 << 2);
                                    const bfloat128 u0 = v_bf16_shuffle_b(up_g, m0, 0, q4_undef_bf16());
                                    const bfloat128 u1 = v_bf16_shuffle_b(up_g, m1, 0, q4_undef_bf16());
                                    const bfloat128 u2 = v_bf16_shuffle_b(up_g, m2, 0, q4_undef_bf16());
                                    const bfloat128 u3 = v_bf16_shuffle_b(up_g, m3, 0, q4_undef_bf16());
                                    m0 += (uchar256)4u; m1 += (uchar256)4u; m2 += (uchar256)4u; m3 += (uchar256)4u;
                                    const bfloat128 k0 = v_bf16_ld_tnsr_b(ci_h, in0); ci_h[1] += 1;
                                    const bfloat128 k1 = v_bf16_ld_tnsr_b(ci_h, in0); ci_h[1] += 1;
                                    const bfloat128 k2 = v_bf16_ld_tnsr_b(ci_h, in0); ci_h[1] += 1;
                                    const bfloat128 k3 = v_bf16_ld_tnsr_b(ci_h, in0); ci_h[1] += 1;
                                    bfloat128 y0 = v_bf16_mul_b(v_bf16_mul_b(k0, un_bf), u0);
                                    bfloat128 y1 = v_bf16_mul_b(v_bf16_mul_b(k1, un_bf), u1);
                                    bfloat128 y2 = v_bf16_mul_b(v_bf16_mul_b(k2, un_bf), u2);
                                    bfloat128 y3 = v_bf16_mul_b(v_bf16_mul_b(k3, un_bf), u3);
                                    if (is_causal) {
                                        y0 = v_bf16_mov_vb(zb, 0, y0, v_u16_cmp_grt_b(u16_lid, (unsigned short)(tr + 0)), 0);
                                        y1 = v_bf16_mov_vb(zb, 0, y1, v_u16_cmp_grt_b(u16_lid, (unsigned short)(tr + 1)), 0);
                                        y2 = v_bf16_mov_vb(zb, 0, y2, v_u16_cmp_grt_b(u16_lid, (unsigned short)(tr + 2)), 0);
                                        y3 = v_bf16_mov_vb(zb, 0, y3, v_u16_cmp_grt_b(u16_lid, (unsigned short)(tr + 3)), 0);
                                    }
                                    v_bf16_st_tnsr(co_h, out0, y0); co_h[1] += 1;
                                    v_bf16_st_tnsr(co_h, out0, y1); co_h[1] += 1;
                                    v_bf16_st_tnsr(co_h, out0, y2); co_h[1] += 1;
                                    v_bf16_st_tnsr(co_h, out0, y3); co_h[1] += 1;
                                }
                            } else {
                                // Tier 3: ZERO-s_f32_ld_g 4-row 512-lane BF16 Minimax exp (exact FP32 diff + 10-op BF16 exp!)
                                const float64 gc_g = v3_rep_dg_dyn(gc_r, (dg_s << 1) | h2);
                                const float64 k_m88 = -88.0f;
                                const bfloat128 kc2 = (bfloat128)(bf16)0.240234375f;
                                const bfloat128 kln2 = (bfloat128)(bf16)0.693359375f;
                                const bfloat128 kone = (bfloat128)(bf16)1.0f;
#pragma nounroll
                                for (int q4 = 0; q4 < 4; ++q4) {
                                    const int l0 = q4 << 2;
                                    const int tr = tr_h + l0;
                                    const int db = 0x80 | ((l0 & 8) << 2) | (l0 & 7);
                                    const float64 g0 = v_f32_shuffle_b(gc_g, (uchar256)(db + 0), 0, q4_undef_f32());
                                    const float64 g1 = v_f32_shuffle_b(gc_g, (uchar256)(db + 1), 0, q4_undef_f32());
                                    const float64 g2 = v_f32_shuffle_b(gc_g, (uchar256)(db + 2), 0, q4_undef_f32());
                                    const float64 g3 = v_f32_shuffle_b(gc_g, (uchar256)(db + 3), 0, q4_undef_f32());
                                    const bfloat128 d0 = convert_float128_to_bfloat128((float128){v_f32_max_b(v_f32_min_b(g0 - gca, zf), k_m88), v_f32_max_b(v_f32_min_b(g0 - gcb, zf), k_m88)}, SW_LINEAR);
                                    const bfloat128 d1 = convert_float128_to_bfloat128((float128){v_f32_max_b(v_f32_min_b(g1 - gca, zf), k_m88), v_f32_max_b(v_f32_min_b(g1 - gcb, zf), k_m88)}, SW_LINEAR);
                                    const bfloat128 d2 = convert_float128_to_bfloat128((float128){v_f32_max_b(v_f32_min_b(g2 - gca, zf), k_m88), v_f32_max_b(v_f32_min_b(g2 - gcb, zf), k_m88)}, SW_LINEAR);
                                    const bfloat128 d3 = convert_float128_to_bfloat128((float128){v_f32_max_b(v_f32_min_b(g3 - gca, zf), k_m88), v_f32_max_b(v_f32_min_b(g3 - gcb, zf), k_m88)}, SW_LINEAR);
                                    bfloat128 e0, e1, e2, e3;
                                    V3_EXP_NEG_BF16_4(d0, d1, d2, d3, kc2, kln2, kone, e0, e1, e2, e3);
                                    const bfloat128 k0 = v_bf16_ld_tnsr_b(ci_h, in0); ci_h[1] += 1;
                                    const bfloat128 k1 = v_bf16_ld_tnsr_b(ci_h, in0); ci_h[1] += 1;
                                    const bfloat128 k2 = v_bf16_ld_tnsr_b(ci_h, in0); ci_h[1] += 1;
                                    const bfloat128 k3 = v_bf16_ld_tnsr_b(ci_h, in0); ci_h[1] += 1;
                                    bfloat128 y0 = v_bf16_mul_b(k0, e0);
                                    bfloat128 y1 = v_bf16_mul_b(k1, e1);
                                    bfloat128 y2 = v_bf16_mul_b(k2, e2);
                                    bfloat128 y3 = v_bf16_mul_b(k3, e3);
                                    if (is_causal) {
                                        y0 = v_bf16_mov_vb(zb, 0, y0, v_u16_cmp_grt_b(u16_lid, (unsigned short)(tr + 0)), 0);
                                        y1 = v_bf16_mov_vb(zb, 0, y1, v_u16_cmp_grt_b(u16_lid, (unsigned short)(tr + 1)), 0);
                                        y2 = v_bf16_mov_vb(zb, 0, y2, v_u16_cmp_grt_b(u16_lid, (unsigned short)(tr + 2)), 0);
                                        y3 = v_bf16_mov_vb(zb, 0, y3, v_u16_cmp_grt_b(u16_lid, (unsigned short)(tr + 3)), 0);
                                    }
                                    v_bf16_st_tnsr(co_h, out0, y0); co_h[1] += 1;
                                    v_bf16_st_tnsr(co_h, out0, y1); co_h[1] += 1;
                                    v_bf16_st_tnsr(co_h, out0, y2); co_h[1] += 1;
                                    v_bf16_st_tnsr(co_h, out0, y3); co_h[1] += 1;
                                }
                            }
                        }
                    }
                }
            }
            return;
        }
        return;
    }
#endif

// =====================================================================================================
// MODE 3: `comb_v3` — sub=0 (8x v_new), sub=1 (hoisted S_update), sub=2 (3-pass 0-NOP out_norm!), sub=3 (cast S)
// =====================================================================================================
#if (Q4_GDNV3_MODE_MASK & 0x28)
    if (mode == 3) {
        const int sub           = (flags >> 3) & 3;
        const int reset_state   = flags & 32;
        const int fused_z       = flags & 64; (void)fused_z;
        const int emit_aux_bf16 = flags & 128;
        const int use_silu      = flags & 256; (void)use_silu;
        const int batched_seq   = Q4_GDNV3_C128 ? ((flags >> 11) & 1) : 0;
        const int ch = param_n;

        if (sub == 0) {
            // v_new_bf16: 4-row unrolled 1-op pure BF16 `v_bf16_sub_b`
            for (int item = start[1]; item < end[1]; ++item) {
                const int h = Q4_GDNV3_C128 ? (item >> 2) : (item >> 3);
                const int t_start = (Q4_GDNV3_C128 ? (item & 3) : (item & 7)) << 5;
                int5 c = {0, t_start, h, 0, 0};
                int5 o = c;
                bfloat128 u0 = v_bf16_ld_tnsr_b(c, in0), w0 = v_bf16_ld_tnsr_b(c, in1); c[1] += 1;
                bfloat128 u1 = v_bf16_ld_tnsr_b(c, in0), w1 = v_bf16_ld_tnsr_b(c, in1); c[1] += 1;
                bfloat128 u2 = v_bf16_ld_tnsr_b(c, in0), w2 = v_bf16_ld_tnsr_b(c, in1); c[1] += 1;
                bfloat128 u3 = v_bf16_ld_tnsr_b(c, in0), w3 = v_bf16_ld_tnsr_b(c, in1); c[1] += 1;
#pragma nounroll
                for (int dt = 0; dt < 7; ++dt) {
                    const bfloat128 d0 = v_bf16_sub_b(u0, w0), d1 = v_bf16_sub_b(u1, w1);
                    const bfloat128 d2 = v_bf16_sub_b(u2, w2), d3 = v_bf16_sub_b(u3, w3);
                    u0 = v_bf16_ld_tnsr_b(c, in0); w0 = v_bf16_ld_tnsr_b(c, in1); c[1] += 1;
                    u1 = v_bf16_ld_tnsr_b(c, in0); w1 = v_bf16_ld_tnsr_b(c, in1); c[1] += 1;
                    u2 = v_bf16_ld_tnsr_b(c, in0); w2 = v_bf16_ld_tnsr_b(c, in1); c[1] += 1;
                    u3 = v_bf16_ld_tnsr_b(c, in0); w3 = v_bf16_ld_tnsr_b(c, in1); c[1] += 1;
                    v_bf16_st_tnsr(o, out0, d0); o[1] += 1;
                    v_bf16_st_tnsr(o, out0, d1); o[1] += 1;
                    v_bf16_st_tnsr(o, out0, d2); o[1] += 1;
                    v_bf16_st_tnsr(o, out0, d3); o[1] += 1;
                }
                v_bf16_st_tnsr(o, out0, v_bf16_sub_b(u0, w0)); o[1] += 1;
                v_bf16_st_tnsr(o, out0, v_bf16_sub_b(u1, w1)); o[1] += 1;
                v_bf16_st_tnsr(o, out0, v_bf16_sub_b(u2, w2)); o[1] += 1;
                v_bf16_st_tnsr(o, out0, v_bf16_sub_b(u3, w3));
            }
            return;
        }

        if (sub == 1) {
            // S_update: compact predicated loop (1 copy -> fits inside pack_prep.o with ZERO I-cache switch!)
            int prev_h = -1;
            float64 decay_end = 0.0f;
            const int do_mac = !reset_state;
            for (int item = start[1]; item < end[1]; ++item) {
                const int h = item >> 3;
                const int k_start = (item & 7) << 4;
                if (do_mac && h != prev_h) {
                    const int mh = batched_seq ? (h & 31) : h;
                    const int mc = batched_seq ? (h >> 5) : ch;
                    decay_end = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, mh, mc, 0, 0}, in3));
                    prev_h = h;
                }
                int5 c0 = {0, k_start, h, 0, 0}, c1 = {64, k_start, h, 0, 0};
                int5 o0 = c0, o1 = c1;
#pragma nounroll
                for (int dk = 0; dk < 16; dk += 4) {
                    float128 r0 = {v_f32_ld_tnsr_b(c0, in4), v_f32_ld_tnsr_b(c1, in4)};
                    float128 s0 = {v_f32_ld_tnsr_b(c0, in2, 0, 0.0f, do_mac, 0), v_f32_ld_tnsr_b(c1, in2, 0, 0.0f, do_mac, 0)};
                    c0[1] += 1; c1[1] += 1;
                    float128 r1 = {v_f32_ld_tnsr_b(c0, in4), v_f32_ld_tnsr_b(c1, in4)};
                    float128 s1 = {v_f32_ld_tnsr_b(c0, in2, 0, 0.0f, do_mac, 0), v_f32_ld_tnsr_b(c1, in2, 0, 0.0f, do_mac, 0)};
                    c0[1] += 1; c1[1] += 1;
                    float128 r2 = {v_f32_ld_tnsr_b(c0, in4), v_f32_ld_tnsr_b(c1, in4)};
                    float128 s2 = {v_f32_ld_tnsr_b(c0, in2, 0, 0.0f, do_mac, 0), v_f32_ld_tnsr_b(c1, in2, 0, 0.0f, do_mac, 0)};
                    c0[1] += 1; c1[1] += 1;
                    float128 r3 = {v_f32_ld_tnsr_b(c0, in4), v_f32_ld_tnsr_b(c1, in4)};
                    float128 s3 = {v_f32_ld_tnsr_b(c0, in2, 0, 0.0f, do_mac, 0), v_f32_ld_tnsr_b(c1, in2, 0, 0.0f, do_mac, 0)};
                    c0[1] += 1; c1[1] += 1;
                    r0 = v_f32_mac_x2_b(s0, decay_end, decay_end, r0, 0);
                    r1 = v_f32_mac_x2_b(s1, decay_end, decay_end, r1, 0);
                    r2 = v_f32_mac_x2_b(s2, decay_end, decay_end, r2, 0);
                    r3 = v_f32_mac_x2_b(s3, decay_end, decay_end, r3, 0);
                    int5 b0 = o0;
                    v_f32_st_tnsr(o0, out1, r0.v1); v_f32_st_tnsr(o1, out1, r0.v2); o0[1] += 1; o1[1] += 1;
                    v_f32_st_tnsr(o0, out1, r1.v1); v_f32_st_tnsr(o1, out1, r1.v2); o0[1] += 1; o1[1] += 1;
                    v_f32_st_tnsr(o0, out1, r2.v1); v_f32_st_tnsr(o1, out1, r2.v2); o0[1] += 1; o1[1] += 1;
                    v_f32_st_tnsr(o0, out1, r3.v1); v_f32_st_tnsr(o1, out1, r3.v2); o0[1] += 1; o1[1] += 1;
                    v_bf16_st_tnsr(b0, out3, convert_float128_to_bfloat128(r0, SW_LINEAR), 0, emit_aux_bf16, 0); b0[1] += 1;
                    v_bf16_st_tnsr(b0, out3, convert_float128_to_bfloat128(r1, SW_LINEAR), 0, emit_aux_bf16, 0); b0[1] += 1;
                    v_bf16_st_tnsr(b0, out3, convert_float128_to_bfloat128(r2, SW_LINEAR), 0, emit_aux_bf16, 0); b0[1] += 1;
                    v_bf16_st_tnsr(b0, out3, convert_float128_to_bfloat128(r3, SW_LINEAR), 0, emit_aux_bf16, 0);
                }
            }
            return;
        }

#if (Q4_GDNV3_MODE_MASK & 0x08)
        if (sub == 2) {
            // 3-Pass 32-Token Batched out_norm: ZERO RSQRT NOPs + 8-Op VRF-Shuffle Sigmoid + FP8 Z descale + SW-Pipelined z loads!
            const int row_base  = param_n;
            const int sliced_z  = flags & 512;
            const int apply_fp8 = (flags >> 12) & 1;
            const int z_col_off = fused_z ? 8192 : 0;
            const float64 inv_128 = 1.0f / 128.0f;
            const uint64 l8 = u_lanes & 7u;
            const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
            const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
            const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
            const uchar256 m4 = *((const uchar256*)&c4_u);
            const uchar256 m2 = *((const uchar256*)&c2_u);
            const uchar256 m1 = *((const uchar256*)&c1_u);
            const bfloat128 nw_bf = convert_float128_to_bfloat128((float128){
                v_f32_ld_tnsr_b((int5){0,  0, 0, 0, 0}, in8),
                v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, in8)}, SW_LINEAR);
            bfloat128 sig_c0, sig_c1;
            Q4_BF16_SIG_INIT(sig_c0, sig_c1);
            const bfloat128 k256 = (bfloat128)(bf16)256.0f;

#define V3_OUT_PASS1_ADD(TA, TB) do {                                                                 \
                _Pragma("nounroll")                                                                   \
                for (int q8 = 0; q8 < 8; ++q8) {                                                      \
                    const int vb = q8 << 2;                                                           \
                    const bfloat128 a0_ = v_bf16_ld_tnsr_b(c, TA), b0_ = v_bf16_ld_tnsr_b(c, TB); c[1] += 1; \
                    const bfloat128 a1_ = v_bf16_ld_tnsr_b(c, TA), b1_ = v_bf16_ld_tnsr_b(c, TB); c[1] += 1; \
                    const bfloat128 a2_ = v_bf16_ld_tnsr_b(c, TA), b2_ = v_bf16_ld_tnsr_b(c, TB); c[1] += 1; \
                    const bfloat128 a3_ = v_bf16_ld_tnsr_b(c, TA), b3_ = v_bf16_ld_tnsr_b(c, TB); c[1] += 1; \
                    const bfloat128 o0_ = v_bf16_add_b(a0_, b0_), o1_ = v_bf16_add_b(a1_, b1_);       \
                    const bfloat128 o2_ = v_bf16_add_b(a2_, b2_), o3_ = v_bf16_add_b(a3_, b3_);       \
                    const float128 p0_ = v_bf16_mul_acc32_b(o0_, o0_, 0);                             \
                    const float128 p1_ = v_bf16_mul_acc32_b(o1_, o1_, 0);                             \
                    const float128 p2_ = v_bf16_mul_acc32_b(o2_, o2_, 0);                             \
                    const float128 p3_ = v_bf16_mul_acc32_b(o3_, o3_, 0);                             \
                    v3_obf_vlm[vb + 0] = v_bf16_mul_b(o0_, nw_bf);                                    \
                    v3_obf_vlm[vb + 1] = v_bf16_mul_b(o1_, nw_bf);                                    \
                    v3_obf_vlm[vb + 2] = v_bf16_mul_b(o2_, nw_bf);                                    \
                    v3_obf_vlm[vb + 3] = v_bf16_mul_b(o3_, nw_bf);                                    \
                    v3_osq_vlm[vb + 0] = p0_.v1 + p0_.v2;                                             \
                    v3_osq_vlm[vb + 1] = p1_.v1 + p1_.v2;                                             \
                    v3_osq_vlm[vb + 2] = p2_.v1 + p2_.v2;                                             \
                    v3_osq_vlm[vb + 3] = p3_.v1 + p3_.v2;                                             \
                }                                                                                     \
            } while (0)

#define V3_OUT_PASS1_ONLY(TA) do {                                                                    \
                _Pragma("nounroll")                                                                   \
                for (int q8 = 0; q8 < 8; ++q8) {                                                      \
                    const int vb = q8 << 2;                                                           \
                    const bfloat128 o0_ = v_bf16_ld_tnsr_b(c, TA); c[1] += 1;                         \
                    const bfloat128 o1_ = v_bf16_ld_tnsr_b(c, TA); c[1] += 1;                         \
                    const bfloat128 o2_ = v_bf16_ld_tnsr_b(c, TA); c[1] += 1;                         \
                    const bfloat128 o3_ = v_bf16_ld_tnsr_b(c, TA); c[1] += 1;                         \
                    const float128 p0_ = v_bf16_mul_acc32_b(o0_, o0_, 0);                             \
                    const float128 p1_ = v_bf16_mul_acc32_b(o1_, o1_, 0);                             \
                    const float128 p2_ = v_bf16_mul_acc32_b(o2_, o2_, 0);                             \
                    const float128 p3_ = v_bf16_mul_acc32_b(o3_, o3_, 0);                             \
                    v3_obf_vlm[vb + 0] = v_bf16_mul_b(o0_, nw_bf);                                    \
                    v3_obf_vlm[vb + 1] = v_bf16_mul_b(o1_, nw_bf);                                    \
                    v3_obf_vlm[vb + 2] = v_bf16_mul_b(o2_, nw_bf);                                    \
                    v3_obf_vlm[vb + 3] = v_bf16_mul_b(o3_, nw_bf);                                    \
                    v3_osq_vlm[vb + 0] = p0_.v1 + p0_.v2;                                             \
                    v3_osq_vlm[vb + 1] = p1_.v1 + p1_.v2;                                             \
                    v3_osq_vlm[vb + 2] = p2_.v1 + p2_.v2;                                             \
                    v3_osq_vlm[vb + 3] = p3_.v1 + p3_.v2;                                             \
                }                                                                                     \
            } while (0)

#define V3_OUT_PASS3_4(RP_BF, IS_HI, VB, DO_SILU_C) do {                                              \
                const unsigned char xbm_ = (IS_HI) ? 0x88u : 0x80u;                                   \
                const bfloat128 z0_ = v_bf16_mul_b(v_bf16_ld_tnsr_b(cz, in7, SW_L0CS), v_bf16_mul_b(z_ws, v_bf16_shuffle_b(xgv, (uchar256)(unsigned char)(xbm_ + 0u), 0, q4_undef_bf16()))); cz[1] += 1; \
                const bfloat128 z1_ = v_bf16_mul_b(v_bf16_ld_tnsr_b(cz, in7, SW_L0CS), v_bf16_mul_b(z_ws, v_bf16_shuffle_b(xgv, (uchar256)(unsigned char)(xbm_ + 2u), 0, q4_undef_bf16()))); cz[1] += 1; \
                const bfloat128 z2_ = v_bf16_mul_b(v_bf16_ld_tnsr_b(cz, in7, SW_L0CS), v_bf16_mul_b(z_ws, v_bf16_shuffle_b(xgv, (uchar256)(unsigned char)(xbm_ + 4u), 0, q4_undef_bf16()))); cz[1] += 1; \
                const bfloat128 z3_ = v_bf16_mul_b(v_bf16_ld_tnsr_b(cz, in7, SW_L0CS), v_bf16_mul_b(z_ws, v_bf16_shuffle_b(xgv, (uchar256)(unsigned char)(xbm_ + 6u), 0, q4_undef_bf16()))); cz[1] += 1; \
                bfloat128 sg0_, sg1_, sg2_, sg3_, rr0_, rr1_, rr2_, rr3_;                             \
                Q4_BF16_SIG4(z0_, z1_, z2_, z3_, sig_c0, sig_c1, k256, (bf16)0.5f, sg0_, sg1_, sg2_, sg3_); \
                V3_GET_RK4((RP_BF), (IS_HI), rr0_, rr1_, rr2_, rr3_);                                 \
                if (DO_SILU_C) {                                                                      \
                    sg0_ = v_bf16_mul_b(sg0_, z0_); sg1_ = v_bf16_mul_b(sg1_, z1_);                   \
                    sg2_ = v_bf16_mul_b(sg2_, z2_); sg3_ = v_bf16_mul_b(sg3_, z3_);                   \
                }                                                                                     \
                const bfloat128 s0_ = v_bf16_mul_b(sg0_, rr0_);                                       \
                const bfloat128 s1_ = v_bf16_mul_b(sg1_, rr1_);                                       \
                const bfloat128 s2_ = v_bf16_mul_b(sg2_, rr2_);                                       \
                const bfloat128 s3_ = v_bf16_mul_b(sg3_, rr3_);                                       \
                v_bf16_st_tnsr(co, out2, v_bf16_mul_b(v3_obf_vlm[(VB) + 0], s0_)); co[1] += 1;        \
                v_bf16_st_tnsr(co, out2, v_bf16_mul_b(v3_obf_vlm[(VB) + 1], s1_)); co[1] += 1;        \
                v_bf16_st_tnsr(co, out2, v_bf16_mul_b(v3_obf_vlm[(VB) + 2], s2_)); co[1] += 1;        \
                v_bf16_st_tnsr(co, out2, v_bf16_mul_b(v3_obf_vlm[(VB) + 3], s3_)); co[1] += 1;        \
            } while (0)

            for (int item = start[1]; item < end[1]; ++item) {
                // Contiguous row-streaming across all 32 heads (`h` inner, `t_blk` outer) -> 100% HBM row-buffer hits!
                const int h       = item & 31;
                const int t_blk   = item >> 5;
                const int ch_i    = Q4_GDNV3_C128 ? (t_blk >> 2) : (t_blk >> 3);
                const int t_start = (Q4_GDNV3_C128 ? (t_blk & 3) : (t_blk & 7)) << 5;
                const int o_col   = h << 7;
                const int z_col   = sliced_z ? ((h & 7) << 7) : (z_col_off + o_col);
                const int z_slc   = sliced_z ? (h >> 3) : 0;
                const int row_t   = row_base + (Q4_GDNV3_C128 ? (ch_i << 7) : (ch_i << 8)) + t_start;
                const int h_in    = batched_seq ? ((ch_i << 5) | h) : h;
                int5 c  = {0, t_start, h_in, 0, 0};
                int5 cz = {z_col, row_t, z_slc, 0, 0};
                int5 co = {o_col, row_t, 0, 0, 0};

                // Pass 1: Load 32 tokens of `o` -> `o * nw_bf` + `sum_sq` in VLM
                if (batched_seq || ch_i == 0) {
                    if (!reset_state) { V3_OUT_PASS1_ADD(in1, in0); }
                    else              { V3_OUT_PASS1_ONLY(in1);     }
                } else if (!Q4_GDNV3_C128 || ch_i == 1) {
                    V3_OUT_PASS1_ADD(in6, in5);
                } else {
                    V3_OUT_PASS1_ADD(in4, in3);
                }

                // Pass 2: 4x-interleaved float128 x2 reduction + 2-NR FP32 RSQRT (0 NOPs!) -> 4 BF16 vectors
                float64 q0, q1, q2, q3, q4v, q5, q6, q7;
                V3_PACK16_TO_4(v3_osq_vlm, 0,  q0,  q1, q2, q3);
                V3_PACK16_TO_4(v3_osq_vlm, 16, q4v, q5, q6, q7);
                float128 ra, rb, rc, rd;
                V3_REDUCE_RSQRT_32TOK(((float128){q0, q1}), ((float128){q2, q3}),
                                      ((float128){q4v, q5}), ((float128){q6, q7}),
                                      inv_128, norm_eps, m4, m2, m1, ra, rb, rc, rd);
                v3_ork_vlm[0] = v_convert_f32_to_bf16_all_b(ra);
                v3_ork_vlm[1] = v_convert_f32_to_bf16_all_b(rb);
                v3_ork_vlm[2] = v_convert_f32_to_bf16_all_b(rc);
                v3_ork_vlm[3] = v_convert_f32_to_bf16_all_b(rd);

                // Pass 3: SW-pipelined 8-Op VRF-Shuffle BF16 Sigmoid + FP8 Z descale (`SW_L0CS` on HBM/L2 z_in!) + fused scale & store!
                bfloat128 z_ws = (bfloat128)(bf16)1.0f;
                bfloat128 z_xs = (bfloat128)(bf16)1.0f;
                if (apply_fp8) {
                    const int zc = 8192 + o_col;
                    const float64 ws_lo = v_f32_ld_tnsr_b((int5){zc,      0, 0, 0, 0}, in3);
                    const float64 ws_hi = v_f32_ld_tnsr_b((int5){zc + 64, 0, 0, 0, 0}, in3);
                    z_ws = v_convert_f32_to_bf16_all_b((float128){ws_lo, ws_hi});
                    const float64 xs_f = v_f32_ld_tnsr_b((int5){row_t & ~63, 0, 0, 0, 0}, in2);
                    z_xs = v_convert_f32_to_bf16_all_b((float128){xs_f, xs_f});
                }
                const int dg_hi_base = ((row_t >> 5) & 1) << 1;
                if (!use_silu) {
                    bfloat128 pz0 = v_bf16_ld_tnsr_b(cz, in7, SW_L0CS); cz[1] += 1;
                    bfloat128 pz1 = v_bf16_ld_tnsr_b(cz, in7, SW_L0CS); cz[1] += 1;
                    bfloat128 pz2 = v_bf16_ld_tnsr_b(cz, in7, SW_L0CS); cz[1] += 1;
                    bfloat128 pz3 = v_bf16_ld_tnsr_b(cz, in7, SW_L0CS); cz[1] += 1;
#define V3_OUT_PASS3_PIPE4(RP_BF, IS_HI, VB, DO_PRE) do {                                             \
                        const unsigned char xbm_ = (IS_HI) ? 0x88u : 0x80u;                           \
                        const bfloat128 sz0_ = v_bf16_mul_b(pz0, v_bf16_mul_b(z_ws, v_bf16_shuffle_b(xgv, (uchar256)(unsigned char)(xbm_ + 0u), 0, q4_undef_bf16()))); \
                        const bfloat128 sz1_ = v_bf16_mul_b(pz1, v_bf16_mul_b(z_ws, v_bf16_shuffle_b(xgv, (uchar256)(unsigned char)(xbm_ + 2u), 0, q4_undef_bf16()))); \
                        const bfloat128 sz2_ = v_bf16_mul_b(pz2, v_bf16_mul_b(z_ws, v_bf16_shuffle_b(xgv, (uchar256)(unsigned char)(xbm_ + 4u), 0, q4_undef_bf16()))); \
                        const bfloat128 sz3_ = v_bf16_mul_b(pz3, v_bf16_mul_b(z_ws, v_bf16_shuffle_b(xgv, (uchar256)(unsigned char)(xbm_ + 6u), 0, q4_undef_bf16()))); \
                        if (DO_PRE) {                                                                 \
                            pz0 = v_bf16_ld_tnsr_b(cz, in7, SW_L0CS); cz[1] += 1;                     \
                            pz1 = v_bf16_ld_tnsr_b(cz, in7, SW_L0CS); cz[1] += 1;                     \
                            pz2 = v_bf16_ld_tnsr_b(cz, in7, SW_L0CS); cz[1] += 1;                     \
                            pz3 = v_bf16_ld_tnsr_b(cz, in7, SW_L0CS); cz[1] += 1;                     \
                        }                                                                             \
                        bfloat128 sg0_, sg1_, sg2_, sg3_, rr0_, rr1_, rr2_, rr3_;                     \
                        Q4_BF16_SIG4(sz0_, sz1_, sz2_, sz3_, sig_c0, sig_c1, k256, (bf16)0.5f, sg0_, sg1_, sg2_, sg3_); \
                        V3_GET_RK4((RP_BF), (IS_HI), rr0_, rr1_, rr2_, rr3_);                         \
                        const bfloat128 s0_ = v_bf16_mul_b(sg0_, rr0_);                               \
                        const bfloat128 s1_ = v_bf16_mul_b(sg1_, rr1_);                               \
                        const bfloat128 s2_ = v_bf16_mul_b(sg2_, rr2_);                               \
                        const bfloat128 s3_ = v_bf16_mul_b(sg3_, rr3_);                               \
                        v_bf16_st_tnsr(co, out2, v_bf16_mul_b(v3_obf_vlm[(VB) + 0], s0_)); co[1] += 1;\
                        v_bf16_st_tnsr(co, out2, v_bf16_mul_b(v3_obf_vlm[(VB) + 1], s1_)); co[1] += 1;\
                        v_bf16_st_tnsr(co, out2, v_bf16_mul_b(v3_obf_vlm[(VB) + 2], s2_)); co[1] += 1;\
                        v_bf16_st_tnsr(co, out2, v_bf16_mul_b(v3_obf_vlm[(VB) + 3], s3_)); co[1] += 1;\
                    } while (0)
#pragma nounroll
                    for (int q4 = 0; q4 < 3; ++q4) {
                        const bfloat128 rp = v3_ork_vlm[q4];
                        const bfloat128 xgv = v3_bf16_bcast64_8(z_xs, dg_hi_base | (q4 >> 1), q4 & 1);
                        const int vb0 = q4 << 3;
                        V3_OUT_PASS3_PIPE4(rp, 0, vb0,     1);
                        V3_OUT_PASS3_PIPE4(rp, 1, vb0 + 4, 1);
                    }
                    {
                        const bfloat128 rp = v3_ork_vlm[3];
                        const bfloat128 xgv = v3_bf16_bcast64_8(z_xs, dg_hi_base | 1, 1);
                        V3_OUT_PASS3_PIPE4(rp, 0, 24, 1);
                        V3_OUT_PASS3_PIPE4(rp, 1, 28, 0);
                    }
#undef V3_OUT_PASS3_PIPE4
                } else {
#pragma nounroll
                    for (int q4 = 0; q4 < 4; ++q4) {
                        const bfloat128 rp = v3_ork_vlm[q4];
                        const bfloat128 xgv = v3_bf16_bcast64_8(z_xs, dg_hi_base | (q4 >> 1), q4 & 1);
                        const int vb0 = q4 << 3;
                        V3_OUT_PASS3_4(rp, 0, vb0,     1);
                        V3_OUT_PASS3_4(rp, 1, vb0 + 4, 1);
                    }
                }
            }
#undef V3_OUT_PASS1_ADD
#undef V3_OUT_PASS1_ONLY
#undef V3_OUT_PASS3_4
            return;
        }

        if (sub == 3) {
            // cast_S_bf16: in2=S_f32 [128,128,32] F32 -> out3=s_S_bf16 [128,128,32] BF16
            for (int item = start[1]; item < end[1]; ++item) {
                const int h = item >> 3;
                const int k_start = (item & 7) << 4;
                int5 c0 = {0, k_start, h, 0, 0}, c1 = {64, k_start, h, 0, 0};
                int5 o0 = c0;
#pragma nounroll
                for (int dk = 0; dk < 16; dk += 4) {
                    const float128 s0 = {v_f32_ld_tnsr_b(c0, in2), v_f32_ld_tnsr_b(c1, in2)}; c0[1] += 1; c1[1] += 1;
                    const float128 s1 = {v_f32_ld_tnsr_b(c0, in2), v_f32_ld_tnsr_b(c1, in2)}; c0[1] += 1; c1[1] += 1;
                    const float128 s2 = {v_f32_ld_tnsr_b(c0, in2), v_f32_ld_tnsr_b(c1, in2)}; c0[1] += 1; c1[1] += 1;
                    const float128 s3 = {v_f32_ld_tnsr_b(c0, in2), v_f32_ld_tnsr_b(c1, in2)}; c0[1] += 1; c1[1] += 1;
                    v_bf16_st_tnsr(o0, out3, convert_float128_to_bfloat128(s0, SW_LINEAR)); o0[1] += 1;
                    v_bf16_st_tnsr(o0, out3, convert_float128_to_bfloat128(s1, SW_LINEAR)); o0[1] += 1;
                    v_bf16_st_tnsr(o0, out3, convert_float128_to_bfloat128(s2, SW_LINEAR)); o0[1] += 1;
                    v_bf16_st_tnsr(o0, out3, convert_float128_to_bfloat128(s3, SW_LINEAR)); o0[1] += 1;
                }
            }
            return;
        }
#endif
        return;
    }
#endif
}
