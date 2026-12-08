// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernels:
//   Qwen4-35B-A3B (BF16) TURBO MoE Ops (`qwen4_moe_exec.o` Modes 1..4 + `qwen4_moe_batched.o` Modes 5..7)
//   100% Drop-In ABI-Compatible with `qwen4_moe_ops.c` + Opt-In Bank-Split & `split_c=3` 24-TPC Decode!
//
// Gaudi2 Silicon Roofline Breakthroughs:
//   - IEEE-754 Magic-FMA Range Reduction + Deg-4 Remez Minimax `2^f` (`max_rel=2.64e-6`, `rms=1.94e-6`, 0 cvt.f32<->i32!)
//   - 1-op HW F32->BF16 Linear Pack (`convert_float128_to_bfloat128(..., SW_LINEAR)` + `st_tnsr pack`, 10x fewer VPU ops!)
//   - Mode 2 (`moe_swiglu_bf16`): Full 512-ch (`4 x float128`) Magic-FMA Deg-4 Remez SiLU + `u` loads & `g*u` hidden inside 2-NR!
//   - Mode 4 (`moe_finalize_shared`): 4 KiB VLM-cached `shared_gate_w` + 4-token batched dot/sigmoid + `mac_x2` + 1-op HW BF16 pack!
//   - Mode 5 (`moe_gather_batched`): Parallel `bin_meta` burst + `topk_idx` 8-way parallel load hidden behind 2048-BF16 copy +
//                                    1-cycle empty-tail skip + opt-in bit 6 (`offset_tok_slots` = `b0*cap + idx`) for 2-bank decode!
//   - Mode 6 (`moe_scatter_batched` / `fin_whole`):
//       * 4 KiB VLM-cached `shared_gate_w` (eliminates per-token HBM re-reads!)
//       * Unconditional parallel `tok_slots[0..7]` & `topk_w[0..7]` burst (eliminates 16 serialized `s_i32_ld_g` stalls!)
//       * Prefill `fin_whole` fast path: 4-token batched `s_gate` dot + 1-call Magic-FMA Deg-4 Remez sigmoid +
//         inverted `(h, c)` 4 KiB contiguous-burst HBM streams into 8 KiB VLM accumulator + `mac_x2` + 1-op BF16 pack!
//       * Real-Text `R=8` Decode fast path: `split_c in {1, 2, 3, 4, 8}` (`split_c=3` -> 3x8=24 TPCs 100% wave eff,
//         pure-VRF 5..6x float128 accumulators with ZERO VLM spills!) + opt-in `bank_filter` (bits 8..9) for zero-reset 2-bank!
//   - Mode 7 (`moe_r1_sum8_finalize`): Magic-FMA Deg-4 Remez sigmoid + dual-issue `v_f32_mac_x2_b`!
//
// LUT-free, small_vlm = 0, 80 KiB Large-VLM, all `.text < 32 KiB`, `-Wall -Werror`.
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_MOE_MODE_MASK
#define Q4_MOE_MODE_MASK 0x1e
#endif

#if (Q4_MOE_MODE_MASK & 0x50)
// Shared-gate weight cache (loaded ONCE per TPC! 4 KiB BF16 / 8 KiB F32)
__local__ bfloat128 moe_gw_bf16[16];
__local__ float64   moe_gw_f32[32];
#endif

#if (Q4_MOE_MODE_MASK & 0xd0)
// 1-vector Magic-FMA sigmoid(x) (holds 1..4 tokens in Dual Groups 0..3!)
static inline float64 moe_sigmoid_1vec(float64 x) {
    const float64 zc  = v_f32_min_b(v_f32_max_b(x, -87.0f), 87.0f);
    const float64 u   = v_f32_mac_b(zc, -1.4426950408889634f, (float64)12583039.0f);
    const float64 nk  = (float64)12583039.0f - u;
    const float64 pw  = as_float64(as_int64(u) << 23);
    const float64 t   = v_f32_mac_b(zc, -1.4426950408889634f, nk);
#ifdef Q4_MOE_SIG_COMPACT
    const float64 t2  = t * t;
    const float64 p01 = v_f32_mac_b(t, (float64)0.6931218505f, (float64)0.9999992847f);
    const float64 p23 = v_f32_mac_b(t, (float64)0.0559177473f, (float64)0.2402466089f);
    const float64 t4  = t2 * t2;
    const float64 p03 = v_f32_mac_b(p23, t2, p01);
    const float64 p   = v_f32_mac_b((float64)0.0095732240f, t4, p03);
    const float64 d   = v_f32_mac_b(p, pw, (float64)1.0f);
    const float64 nd  = -d;
    float64 e = as_float64((int64)0x7ef311c3 - as_int64(d));
    e = e * v_f32_mac_b(nd, e, (float64)2.0f);
    e = e * v_f32_mac_b(nd, e, (float64)2.0f);
#else
    float64 p = v_f32_mac_b(t, (float64)0.0013333558f, (float64)0.0096181291f);
    p = v_f32_mac_b(p, t, (float64)0.0555041087f);
    p = v_f32_mac_b(p, t, (float64)0.2402265070f);
    p = v_f32_mac_b(p, t, (float64)0.6931471806f);
    p = v_f32_mac_b(p, t, (float64)1.0000000000f);
    const float64 d   = v_f32_mac_b(p, pw, (float64)1.0f);
    const float64 nd  = -d;
    float64 e = as_float64((int64)0x7ef311c3 - as_int64(d));
    e = e * v_f32_mac_b(nd, e, (float64)2.0f);
    e = e * v_f32_mac_b(nd, e, (float64)2.0f);
    e = v_f32_mac_b(e, v_f32_mac_b(nd, e, (float64)1.0f), e);
#endif
    return e;
}

static inline float64 moe_rep_dg(float64 v, int dg) {
    if (dg == 0) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), v);
    if (dg == 1) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), v);
    if (dg == 2) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), v);
    return              v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), v);
}

// 8-op 4->1 Dual-Group Reduction Packer: packs 4 tokens' 64-lane sums into DG 0..3 of ONE float64!
#define MOE_PACK_SUM4_TO_1(SQ0, SQ1, SQ2, SQ3, Q_OUT) do {                                            \
    const float64 a_ = v_f32_mov_dual_group_all_b((SQ1), DM_ALL_MASK, 0,0,2,2, MkWrA(0,3,0,3), (SQ0)); \
    const float64 b_ = v_f32_mov_dual_group_all_b((SQ0), DM_ALL_MASK, 1,1,3,3, MkWrA(3,0,3,0), (SQ1)); \
    const float64 c_ = v_f32_mov_dual_group_all_b((SQ3), DM_ALL_MASK, 0,0,2,2, MkWrA(0,3,0,3), (SQ2)); \
    const float64 d_ = v_f32_mov_dual_group_all_b((SQ2), DM_ALL_MASK, 1,1,3,3, MkWrA(3,0,3,0), (SQ3)); \
    const float128 p_ = v_f32_add_x2_b((float128){a_, c_}, b_, d_);                                   \
    const float64 e_ = v_f32_mov_dual_group_all_b(p_.v2, DM_ALL_MASK, 0,1,0,1, MkWrA(0,0,3,3), p_.v1); \
    const float64 f_ = v_f32_mov_dual_group_all_b(p_.v1, DM_ALL_MASK, 2,3,2,3, MkWrA(3,3,0,0), p_.v2); \
    (Q_OUT) = e_ + f_;                                                                                \
} while (0)

// Reduce within each 16-lane Dual Group (for 4 tokens packed in DG 0..3!) — compact 3-iter shuffle loop!
static inline float64 moe_reduce16_l8(float64 q, uint64 l8) {
    q += v_f32_mov_group_b(q, DM_ALL_MASK, DM_SWAP_GRP, q);
#pragma nounroll
    for (int b = 4; b >= 1; b >>= 1) {
        const uint64 cu = ((l8 ^ (unsigned int)b) | 0x80u) * 0x01010101u;
        q += v_f32_shuffle_b(q, *((const uchar256*)&cu), 0, q);
    }
    return q;
}

// Full 64-lane horizontal sum — compact 3-iter shuffle loop!
static inline float64 moe_rsum64_l8(float64 v, uint64 l8) {
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v);
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v);
    return moe_reduce16_l8(v, l8);
}
#endif

#if (Q4_MOE_MODE_MASK & 0x04)
// Full 512-channel (`4 x float128`) 0-Spill TRUE-FMA Deg-5 + 3-NR Exact SwiGLU (0 BF16 bit-flips vs FP64!):
//   - BF16 clamp [-87, 87] (-8 ops vs F32 clamp!) & keeps bg0..3 in 4 BF16 regs -> ZERO VLM spills!
//   - Deg-5 + 3-NR rcp -> 0 BF16 flips across all 35K BF16 values in [-87, 87]!
//   - Loads U0..U3 (`in0[I + c ..]`) and computes `G * U` inside the 3-NR rcp latency gaps!
#define MOE_SWIGLU_512_X2(IN_TNSR, M_ROW, C_OFF, I_DIM, OUT_TNSR) do {                                \
    const float64 knle_ = -1.4426950408889634f;                                                       \
    const float64 kone_ =  1.0f;                                                                      \
    const float64 kc5_  =  0.0013333558f;                                                             \
    const bfloat128 bg0_ = v_bf16_ld_tnsr_b((int5){(C_OFF) + 0,   (M_ROW), 0, 0, 0}, (IN_TNSR));      \
    const bfloat128 bg1_ = v_bf16_ld_tnsr_b((int5){(C_OFF) + 128, (M_ROW), 0, 0, 0}, (IN_TNSR));      \
    const bfloat128 bg2_ = v_bf16_ld_tnsr_b((int5){(C_OFF) + 256, (M_ROW), 0, 0, 0}, (IN_TNSR));      \
    const bfloat128 bg3_ = v_bf16_ld_tnsr_b((int5){(C_OFF) + 384, (M_ROW), 0, 0, 0}, (IN_TNSR));      \
    const bfloat128 bc0_ = v_bf16_min_b(v_bf16_max_b(bg0_, (bf16)(-87.0f)), (bf16)(87.0f));           \
    const bfloat128 bc1_ = v_bf16_min_b(v_bf16_max_b(bg1_, (bf16)(-87.0f)), (bf16)(87.0f));           \
    const bfloat128 bc2_ = v_bf16_min_b(v_bf16_max_b(bg2_, (bf16)(-87.0f)), (bf16)(87.0f));           \
    const bfloat128 bc3_ = v_bf16_min_b(v_bf16_max_b(bg3_, (bf16)(-87.0f)), (bf16)(87.0f));           \
    const float128 zc0_ = v_convert_bf16_to_f32_all_b(bc0_);                                          \
    const float128 zc1_ = v_convert_bf16_to_f32_all_b(bc1_);                                          \
    const float128 zc2_ = v_convert_bf16_to_f32_all_b(bc2_);                                          \
    const float128 zc3_ = v_convert_bf16_to_f32_all_b(bc3_);                                          \
    const float128 u0_ = v_f32_madd_x2_vvsv_b(zc0_, knle_, 12583039.0f, knle_, 0);                    \
    const float128 u1_ = v_f32_madd_x2_vvsv_b(zc1_, knle_, 12583039.0f, knle_, 0);                    \
    const float128 u2_ = v_f32_madd_x2_vvsv_b(zc2_, knle_, 12583039.0f, knle_, 0);                    \
    const float128 u3_ = v_f32_madd_x2_vvsv_b(zc3_, knle_, 12583039.0f, knle_, 0);                    \
    const float128 nk0_ = v_f32_madd_x2_vvsv_b(u0_, kone_, 12583039.0f, kone_, SW_NEG);               \
    const float128 nk1_ = v_f32_madd_x2_vvsv_b(u1_, kone_, 12583039.0f, kone_, SW_NEG);               \
    const float128 nk2_ = v_f32_madd_x2_vvsv_b(u2_, kone_, 12583039.0f, kone_, SW_NEG);               \
    const float128 nk3_ = v_f32_madd_x2_vvsv_b(u3_, kone_, 12583039.0f, kone_, SW_NEG);               \
    float128 t0_ = v_f32_madd_x2_b(zc0_, knle_, nk0_, knle_, 0);                                      \
    float128 t1_ = v_f32_madd_x2_b(zc1_, knle_, nk1_, knle_, 0);                                      \
    float128 t2_ = v_f32_madd_x2_b(zc2_, knle_, nk2_, knle_, 0);                                      \
    float128 t3_ = v_f32_madd_x2_b(zc3_, knle_, nk3_, knle_, 0);                                      \
    float128 p0_ = v_f32_madd_x2_vvsv_b(t0_, kc5_, 0.0096181291f, kc5_, 0);                           \
    float128 p1_ = v_f32_madd_x2_vvsv_b(t1_, kc5_, 0.0096181291f, kc5_, 0);                           \
    float128 p2_ = v_f32_madd_x2_vvsv_b(t2_, kc5_, 0.0096181291f, kc5_, 0);                           \
    float128 p3_ = v_f32_madd_x2_vvsv_b(t3_, kc5_, 0.0096181291f, kc5_, 0);                           \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, t0_.v1, 0.0555041087f, t0_.v2, 0);                                \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, t1_.v1, 0.0555041087f, t1_.v2, 0);                                \
    p2_ = v_f32_madd_x2_vvsv_b(p2_, t2_.v1, 0.0555041087f, t2_.v2, 0);                                \
    p3_ = v_f32_madd_x2_vvsv_b(p3_, t3_.v1, 0.0555041087f, t3_.v2, 0);                                \
    const float128 pw0_ = {as_float64(as_int64(u0_.v1) << 23), as_float64(as_int64(u0_.v2) << 23)};   \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, t0_.v1, 0.2402265070f, t0_.v2, 0);                                \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, t1_.v1, 0.2402265070f, t1_.v2, 0);                                \
    p2_ = v_f32_madd_x2_vvsv_b(p2_, t2_.v1, 0.2402265070f, t2_.v2, 0);                                \
    p3_ = v_f32_madd_x2_vvsv_b(p3_, t3_.v1, 0.2402265070f, t3_.v2, 0);                                \
    const float128 pw1_ = {as_float64(as_int64(u1_.v1) << 23), as_float64(as_int64(u1_.v2) << 23)};   \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, t0_.v1, 0.6931471806f, t0_.v2, 0);                                \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, t1_.v1, 0.6931471806f, t1_.v2, 0);                                \
    p2_ = v_f32_madd_x2_vvsv_b(p2_, t2_.v1, 0.6931471806f, t2_.v2, 0);                                \
    p3_ = v_f32_madd_x2_vvsv_b(p3_, t3_.v1, 0.6931471806f, t3_.v2, 0);                                \
    const float128 pw2_ = {as_float64(as_int64(u2_.v1) << 23), as_float64(as_int64(u2_.v2) << 23)};   \
    p0_ = v_f32_madd_x2_vvsv_b(p0_, t0_.v1, 1.0f, t0_.v2, 0);                                         \
    p1_ = v_f32_madd_x2_vvsv_b(p1_, t1_.v1, 1.0f, t1_.v2, 0);                                         \
    p2_ = v_f32_madd_x2_vvsv_b(p2_, t2_.v1, 1.0f, t2_.v2, 0);                                         \
    p3_ = v_f32_madd_x2_vvsv_b(p3_, t3_.v1, 1.0f, t3_.v2, 0);                                         \
    const float128 pw3_ = {as_float64(as_int64(u3_.v1) << 23), as_float64(as_int64(u3_.v2) << 23)};   \
    const float128 d0_ = v_f32_madd_x2_vvsv_b(p0_, pw0_.v1, 1.0f, pw0_.v2, 0);                        \
    const float128 d1_ = v_f32_madd_x2_vvsv_b(p1_, pw1_.v1, 1.0f, pw1_.v2, 0);                        \
    const float128 d2_ = v_f32_madd_x2_vvsv_b(p2_, pw2_.v1, 1.0f, pw2_.v2, 0);                        \
    const float128 d3_ = v_f32_madd_x2_vvsv_b(p3_, pw3_.v1, 1.0f, pw3_.v2, 0);                        \
    const bfloat128 bu0_ = v_bf16_ld_tnsr_b((int5){(I_DIM) + (C_OFF) + 0,   (M_ROW), 0, 0, 0}, (IN_TNSR)); \
    const bfloat128 bu1_ = v_bf16_ld_tnsr_b((int5){(I_DIM) + (C_OFF) + 128, (M_ROW), 0, 0, 0}, (IN_TNSR)); \
    const bfloat128 bu2_ = v_bf16_ld_tnsr_b((int5){(I_DIM) + (C_OFF) + 256, (M_ROW), 0, 0, 0}, (IN_TNSR)); \
    const bfloat128 bu3_ = v_bf16_ld_tnsr_b((int5){(I_DIM) + (C_OFF) + 384, (M_ROW), 0, 0, 0}, (IN_TNSR)); \
    float128 e0_ = {as_float64((int64)0x7ef311c3 - as_int64(d0_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d0_.v2))}; \
    float128 e1_ = {as_float64((int64)0x7ef311c3 - as_int64(d1_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d1_.v2))}; \
    float128 e2_ = {as_float64((int64)0x7ef311c3 - as_int64(d2_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d2_.v2))}; \
    float128 e3_ = {as_float64((int64)0x7ef311c3 - as_int64(d3_.v1)), as_float64((int64)0x7ef311c3 - as_int64(d3_.v2))}; \
    t0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 2.0f, e0_.v2, SW_NEG);                                    \
    t1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 2.0f, e1_.v2, SW_NEG);                                    \
    t2_ = v_f32_madd_x2_vvsv_b(d2_, e2_.v1, 2.0f, e2_.v2, SW_NEG);                                    \
    t3_ = v_f32_madd_x2_vvsv_b(d3_, e3_.v1, 2.0f, e3_.v2, SW_NEG);                                    \
    const float128 gu0_ = v_bf16_mul_acc32_b(bg0_, bu0_, 0);                                          \
    const float128 gu1_ = v_bf16_mul_acc32_b(bg1_, bu1_, 0);                                          \
    e0_ = v_f32_mul_x2_b(e0_, t0_.v1, t0_.v2);                                                        \
    e1_ = v_f32_mul_x2_b(e1_, t1_.v1, t1_.v2);                                                        \
    e2_ = v_f32_mul_x2_b(e2_, t2_.v1, t2_.v2);                                                        \
    e3_ = v_f32_mul_x2_b(e3_, t3_.v1, t3_.v2);                                                        \
    const float128 gu2_ = v_bf16_mul_acc32_b(bg2_, bu2_, 0);                                          \
    const float128 gu3_ = v_bf16_mul_acc32_b(bg3_, bu3_, 0);                                          \
    t0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 2.0f, e0_.v2, SW_NEG);                                    \
    t1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 2.0f, e1_.v2, SW_NEG);                                    \
    t2_ = v_f32_madd_x2_vvsv_b(d2_, e2_.v1, 2.0f, e2_.v2, SW_NEG);                                    \
    t3_ = v_f32_madd_x2_vvsv_b(d3_, e3_.v1, 2.0f, e3_.v2, SW_NEG);                                    \
    e0_ = v_f32_mul_x2_b(e0_, t0_.v1, t0_.v2);                                                        \
    e1_ = v_f32_mul_x2_b(e1_, t1_.v1, t1_.v2);                                                        \
    e2_ = v_f32_mul_x2_b(e2_, t2_.v1, t2_.v2);                                                        \
    e3_ = v_f32_mul_x2_b(e3_, t3_.v1, t3_.v2);                                                        \
    t0_ = v_f32_madd_x2_vvsv_b(d0_, e0_.v1, 1.0f, e0_.v2, SW_NEG);                                    \
    t1_ = v_f32_madd_x2_vvsv_b(d1_, e1_.v1, 1.0f, e1_.v2, SW_NEG);                                    \
    t2_ = v_f32_madd_x2_vvsv_b(d2_, e2_.v1, 1.0f, e2_.v2, SW_NEG);                                    \
    t3_ = v_f32_madd_x2_vvsv_b(d3_, e3_.v1, 1.0f, e3_.v2, SW_NEG);                                    \
    e0_ = v_f32_mac_x2_b(e0_, t0_.v1, t0_.v2, e0_, 0);                                                \
    e1_ = v_f32_mac_x2_b(e1_, t1_.v1, t1_.v2, e1_, 0);                                                \
    e2_ = v_f32_mac_x2_b(e2_, t2_.v1, t2_.v2, e2_, 0);                                                \
    e3_ = v_f32_mac_x2_b(e3_, t3_.v1, t3_.v2, e3_, 0);                                                \
    v_bf16_st_tnsr((int5){(C_OFF) + 0,   (M_ROW), 0, 0, 0}, (OUT_TNSR), v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(gu0_, e0_.v1, e0_.v2))); \
    v_bf16_st_tnsr((int5){(C_OFF) + 128, (M_ROW), 0, 0, 0}, (OUT_TNSR), v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(gu1_, e1_.v1, e1_.v2))); \
    v_bf16_st_tnsr((int5){(C_OFF) + 256, (M_ROW), 0, 0, 0}, (OUT_TNSR), v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(gu2_, e2_.v1, e2_.v2))); \
    v_bf16_st_tnsr((int5){(C_OFF) + 384, (M_ROW), 0, 0, 0}, (OUT_TNSR), v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(gu3_, e3_.v1, e3_.v2))); \
} while (0)
#endif

void main(tensor in0, tensor in1, tensor in2,
          tensor bin_meta, tensor bin_w,
          tensor out0, tensor out1, tensor cnt_out,
          int p0, int p1, int p2, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode = flags & 7;
    (void)mode; (void)p0; (void)p1; (void)p2;

#if (Q4_MOE_MODE_MASK & 0x02)
    if (mode == 1) {
        // ---- Mode 1: moe_gather_bf16 (x_in [2048, R] -> x_tile [2048, cap] for bin p0, 512-BF16 burst!) ----
        const int b = p0;
        const int cap = get_dim_size(out0, 1);
        const int cnt = s_i32_ld_g((__global__ int*)gen_addr((int5){1, b, 0, 0, 0}, bin_meta));
        const bfloat128 zbf = (bfloat128)0;

        for (int m = start[1]; m < end[1]; ++m) {
            if (m >= cap) break;
            const int tok = (m < cnt)
                ? s_i32_ld_g((__global__ int*)gen_addr((int5){2 + m, b, 0, 0, 0}, bin_meta))
                : -1;
            if (tok >= 0) {
#pragma nounroll
                for (int c = 0; c < 2048; c += 512) {
                    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c,       tok, 0, 0, 0}, in0);
                    const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){c + 128, tok, 0, 0, 0}, in0);
                    const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){c + 256, tok, 0, 0, 0}, in0);
                    const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){c + 384, tok, 0, 0, 0}, in0);
                    v_bf16_st_tnsr((int5){c,       m, 0, 0, 0}, out0, v0);
                    v_bf16_st_tnsr((int5){c + 128, m, 0, 0, 0}, out0, v1);
                    v_bf16_st_tnsr((int5){c + 256, m, 0, 0, 0}, out0, v2);
                    v_bf16_st_tnsr((int5){c + 384, m, 0, 0, 0}, out0, v3);
                }
            } else {
#pragma nounroll
                for (int c = 0; c < 2048; c += 512) {
                    v_bf16_st_tnsr((int5){c,       m, 0, 0, 0}, out0, zbf);
                    v_bf16_st_tnsr((int5){c + 128, m, 0, 0, 0}, out0, zbf);
                    v_bf16_st_tnsr((int5){c + 256, m, 0, 0, 0}, out0, zbf);
                    v_bf16_st_tnsr((int5){c + 384, m, 0, 0, 0}, out0, zbf);
                }
            }
        }
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x04)
    if (mode == 2) {
        // ---- Mode 2 TURBO: Full 512-ch (4 x float128) Magic-FMA Deg-4 Remez SwiGLU! ----
        const int I = get_dim_size(out0, 0);
        const int skip_pad = (flags >> 3) & 1;
        const int cnt = skip_pad ? s_i32_ld_g((__global__ int*)gen_addr((int5){1, p0, 0, 0, 0}, bin_meta)) : 0x7fffffff;
        const bfloat128 zbf = (bfloat128)0;

#pragma nounroll
        for (int m = start[1]; m < end[1]; ++m) {
            if (skip_pad && m >= cnt) {
#pragma nounroll
                for (int c = 0; c < I; c += 128) {
                    v_bf16_st_tnsr((int5){c, m, 0, 0, 0}, out0, zbf);
                }
                continue;
            }
            int c = 0;
#pragma nounroll
            for (; c + 511 < I; c += 512) {
                MOE_SWIGLU_512_X2(in0, m, c, I, out0);
            }
            // Rare tail for non-512-multiple I (128-ch TRUE-FMA Deg-5 + 3-NR)
#pragma nounroll
            for (; c < I; c += 128) {
                const float64 knle = -1.4426950408889634f;
                const float64 kone = 1.0f;
                const float64 kc5  = 0.0013333558f;
                const bfloat128 bg = v_bf16_ld_tnsr_b((int5){c,     m, 0, 0, 0}, in0);
                const bfloat128 bu = v_bf16_ld_tnsr_b((int5){I + c, m, 0, 0, 0}, in0);
                const float128 zc = v_convert_bf16_to_f32_all_b(v_bf16_min_b(v_bf16_max_b(bg, (bf16)(-87.0f)), (bf16)(87.0f)));
                const float128 uv = v_f32_madd_x2_vvsv_b(zc, knle, 12583039.0f, knle, 0);
                const float128 nk = v_f32_madd_x2_vvsv_b(uv, kone, 12583039.0f, kone, SW_NEG);
                const float128 t  = v_f32_madd_x2_b(zc, knle, nk, knle, 0);
                float128 p = v_f32_madd_x2_vvsv_b(t, kc5, 0.0096181291f, kc5, 0);
                p = v_f32_madd_x2_vvsv_b(p, t.v1, 0.0555041087f, t.v2, 0);
                p = v_f32_madd_x2_vvsv_b(p, t.v1, 0.2402265070f, t.v2, 0);
                p = v_f32_madd_x2_vvsv_b(p, t.v1, 0.6931471806f, t.v2, 0);
                p = v_f32_madd_x2_vvsv_b(p, t.v1, 1.0f, t.v2, 0);
                const float128 d = v_f32_madd_x2_vvsv_b(p, as_float64(as_int64(uv.v1) << 23), 1.0f, as_float64(as_int64(uv.v2) << 23), 0);
                float128 e = {as_float64((int64)0x7ef311c3 - as_int64(d.v1)), as_float64((int64)0x7ef311c3 - as_int64(d.v2))};
                float128 r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
                e = v_f32_mul_x2_b(e, r.v1, r.v2);
                r = v_f32_madd_x2_vvsv_b(d, e.v1, 2.0f, e.v2, SW_NEG);
                e = v_f32_mul_x2_b(e, r.v1, r.v2);
                r = v_f32_madd_x2_vvsv_b(d, e.v1, 1.0f, e.v2, SW_NEG);
                e = v_f32_mac_x2_b(e, r.v1, r.v2, e, 0);
                const float128 gu = v_bf16_mul_acc32_b(bg, bu, 0);
                v_bf16_st_tnsr((int5){c, m, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(v_f32_mul_x2_b(gu, e.v1, e.v2)));
            }
        }
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x08)
    if (mode == 3) {
        // ---- Mode 3 TURBO: Dual-issue `v_f32_mac_x2_b` scatter-add ----
        const int direct_r1 = (flags >> 3) & 1;
        if (direct_r1) {
            const float64 w = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){p0, 0, 0, 0, 0}, in1));
            for (int ct = start[1]; ct < end[1]; ++ct) {
                const int c = ct << 7;
                const float128 df = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, in0), SW_LINEAR);
                const float128 av = {v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, out0),
                                     v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, out0)};
                const float128 r  = v_f32_mac_x2_b(df, w, w, av, 0);
                v_f32_st_tnsr((int5){c,      0, 0, 0, 0}, out0, r.v1);
                v_f32_st_tnsr((int5){c + 64, 0, 0, 0, 0}, out0, r.v2);
            }
            return;
        }

        const int b = p0;
        const int cap = get_dim_size(in0, 1);
        const int cnt = s_i32_ld_g((__global__ int*)gen_addr((int5){1, b, 0, 0, 0}, bin_meta));
        for (int m = start[1]; m < end[1]; ++m) {
            if (m >= cap || m >= cnt) break;
            const int tok = s_i32_ld_g((__global__ int*)gen_addr((int5){2 + m, b, 0, 0, 0}, bin_meta));
            if (tok < 0) continue;
            const float64 w = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){m, b, 0, 0, 0}, bin_w));
#pragma nounroll
            for (int c = 0; c < 2048; c += 256) {
                const float128 d0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c,       m, 0, 0, 0}, in0), SW_LINEAR);
                const float128 d1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c + 128, m, 0, 0, 0}, in0), SW_LINEAR);
                const float128 a0 = {v_f32_ld_tnsr_b((int5){c,       tok, 0, 0, 0}, out0),
                                     v_f32_ld_tnsr_b((int5){c + 64,  tok, 0, 0, 0}, out0)};
                const float128 a1 = {v_f32_ld_tnsr_b((int5){c + 128, tok, 0, 0, 0}, out0),
                                     v_f32_ld_tnsr_b((int5){c + 192, tok, 0, 0, 0}, out0)};
                const float128 r0 = v_f32_mac_x2_b(d0, w, w, a0, 0);
                const float128 r1 = v_f32_mac_x2_b(d1, w, w, a1, 0);
                v_f32_st_tnsr((int5){c,       tok, 0, 0, 0}, out0, r0.v1);
                v_f32_st_tnsr((int5){c + 64,  tok, 0, 0, 0}, out0, r0.v2);
                v_f32_st_tnsr((int5){c + 128, tok, 0, 0, 0}, out0, r1.v1);
                v_f32_st_tnsr((int5){c + 192, tok, 0, 0, 0}, out0, r1.v2);
            }
        }
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x10)
    if (mode == 4) {
        // ---- Mode 4 TURBO: VLM-Cached `shared_gate_w` + 4-Token Batched Magic-FMA Deg-4 Remez Sigmoid + 1-op HW BF16 Pack! ----
        const int w_is_f32 = (flags >> 3) & 1;
        const float64 z0 = 0.0f;
        const float128 z128 = {0.0f, 0.0f};

        const uint64 l8 = read_lane_id_4b_b() & 7u;
        const int n_rows_m4 = end[1] - start[1];

        // Cache shared_gate_w[2048] ONCE per TPC in 4 KiB / 8 KiB VLM only when n_rows >= 2 (skip overhead on R=1..8 decode!)
        if (n_rows_m4 >= 2) {
            if (!w_is_f32) {
#pragma nounroll
                for (int i = 0; i < 16; i += 4) {
                    moe_gw_bf16[i + 0] = v_bf16_ld_tnsr_b((int5){(i + 0) << 7, 0, 0, 0, 0}, in1);
                    moe_gw_bf16[i + 1] = v_bf16_ld_tnsr_b((int5){(i + 1) << 7, 0, 0, 0, 0}, in1);
                    moe_gw_bf16[i + 2] = v_bf16_ld_tnsr_b((int5){(i + 2) << 7, 0, 0, 0, 0}, in1);
                    moe_gw_bf16[i + 3] = v_bf16_ld_tnsr_b((int5){(i + 3) << 7, 0, 0, 0, 0}, in1);
                }
            } else {
#pragma nounroll
                for (int i = 0; i < 32; i += 4) {
                    moe_gw_f32[i + 0] = v_f32_ld_tnsr_b((int5){(i + 0) << 6, 0, 0, 0, 0}, in1);
                    moe_gw_f32[i + 1] = v_f32_ld_tnsr_b((int5){(i + 1) << 6, 0, 0, 0, 0}, in1);
                    moe_gw_f32[i + 2] = v_f32_ld_tnsr_b((int5){(i + 2) << 6, 0, 0, 0, 0}, in1);
                    moe_gw_f32[i + 3] = v_f32_ld_tnsr_b((int5){(i + 3) << 6, 0, 0, 0, 0}, in1);
                }
            }
        }

#define MOE_M4_EMIT_ROW(ROW_R, SG_VEC) do {                                                           \
            _Pragma("nounroll")                                                                       \
            for (int c_ = 0; c_ < 2048; c_ += 512) {                                                  \
                const float128 sf0_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c_ + 0,   (ROW_R), 0, 0, 0}, in2), SW_LINEAR); \
                const float128 sf1_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c_ + 128, (ROW_R), 0, 0, 0}, in2), SW_LINEAR); \
                const float128 sf2_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c_ + 256, (ROW_R), 0, 0, 0}, in2), SW_LINEAR); \
                const float128 sf3_ = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c_ + 384, (ROW_R), 0, 0, 0}, in2), SW_LINEAR); \
                const float128 a0_ = {v_f32_ld_tnsr_b((int5){c_ + 0,   (ROW_R), 0, 0, 0}, out1), v_f32_ld_tnsr_b((int5){c_ + 64,  (ROW_R), 0, 0, 0}, out1)}; \
                const float128 a1_ = {v_f32_ld_tnsr_b((int5){c_ + 128, (ROW_R), 0, 0, 0}, out1), v_f32_ld_tnsr_b((int5){c_ + 192, (ROW_R), 0, 0, 0}, out1)}; \
                const float128 a2_ = {v_f32_ld_tnsr_b((int5){c_ + 256, (ROW_R), 0, 0, 0}, out1), v_f32_ld_tnsr_b((int5){c_ + 320, (ROW_R), 0, 0, 0}, out1)}; \
                const float128 a3_ = {v_f32_ld_tnsr_b((int5){c_ + 384, (ROW_R), 0, 0, 0}, out1), v_f32_ld_tnsr_b((int5){c_ + 448, (ROW_R), 0, 0, 0}, out1)}; \
                const float128 y0_ = v_f32_mac_x2_b(sf0_, (SG_VEC), (SG_VEC), a0_, 0);                \
                const float128 y1_ = v_f32_mac_x2_b(sf1_, (SG_VEC), (SG_VEC), a1_, 0);                \
                const float128 y2_ = v_f32_mac_x2_b(sf2_, (SG_VEC), (SG_VEC), a2_, 0);                \
                const float128 y3_ = v_f32_mac_x2_b(sf3_, (SG_VEC), (SG_VEC), a3_, 0);                \
                v_bf16_st_tnsr((int5){c_ + 0,   (ROW_R), 0, 0, 0}, out0, convert_float128_to_bfloat128(y0_, SW_LINEAR)); \
                v_bf16_st_tnsr((int5){c_ + 128, (ROW_R), 0, 0, 0}, out0, convert_float128_to_bfloat128(y1_, SW_LINEAR)); \
                v_bf16_st_tnsr((int5){c_ + 256, (ROW_R), 0, 0, 0}, out0, convert_float128_to_bfloat128(y2_, SW_LINEAR)); \
                v_bf16_st_tnsr((int5){c_ + 384, (ROW_R), 0, 0, 0}, out0, convert_float128_to_bfloat128(y3_, SW_LINEAR)); \
                v_f32_st_tnsr((int5){c_ + 0,   (ROW_R), 0, 0, 0}, out1, z0);                          \
                v_f32_st_tnsr((int5){c_ + 64,  (ROW_R), 0, 0, 0}, out1, z0);                          \
                v_f32_st_tnsr((int5){c_ + 128, (ROW_R), 0, 0, 0}, out1, z0);                          \
                v_f32_st_tnsr((int5){c_ + 192, (ROW_R), 0, 0, 0}, out1, z0);                          \
                v_f32_st_tnsr((int5){c_ + 256, (ROW_R), 0, 0, 0}, out1, z0);                          \
                v_f32_st_tnsr((int5){c_ + 320, (ROW_R), 0, 0, 0}, out1, z0);                          \
                v_f32_st_tnsr((int5){c_ + 384, (ROW_R), 0, 0, 0}, out1, z0);                          \
                v_f32_st_tnsr((int5){c_ + 448, (ROW_R), 0, 0, 0}, out1, z0);                          \
            }                                                                                         \
        } while (0)

        for (int r = start[1]; r < end[1]; ) {
            float64 sg_arr[4];
            int nb = 1;
            if (!w_is_f32 && (end[1] - r >= 4)) {
                nb = 4;
                float128 d0 = z128, d1 = z128, d2 = z128, d3 = z128;
#pragma nounroll
                for (int i = 0; i < 16; ++i) {
                    const int c = i << 7;
                    const bfloat128 wv = moe_gw_bf16[i];
                    d0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c, r + 0, 0, 0, 0}, in0), wv, d0, 0);
                    d1 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c, r + 1, 0, 0, 0}, in0), wv, d1, 0);
                    d2 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c, r + 2, 0, 0, 0}, in0), wv, d2, 0);
                    d3 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c, r + 3, 0, 0, 0}, in0), wv, d3, 0);
                }
                float64 q_pack;
                MOE_PACK_SUM4_TO_1(d0.v1 + d0.v2, d1.v1 + d1.v2, d2.v1 + d2.v2, d3.v1 + d3.v2, q_pack);
                const float64 sg_all = moe_sigmoid_1vec(moe_reduce16_l8(q_pack, l8));
                sg_arr[0] = moe_rep_dg(sg_all, 0);
                sg_arr[1] = moe_rep_dg(sg_all, 1);
                sg_arr[2] = moe_rep_dg(sg_all, 2);
                sg_arr[3] = moe_rep_dg(sg_all, 3);
            } else {
                float64 dot_v;
                if (!w_is_f32) {
                    float128 d0 = z128, d1 = z128;
                    if (n_rows_m4 >= 2) {
#pragma nounroll
                        for (int i = 0; i < 16; i += 2) {
                            const int c = i << 7;
                            d0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c,       r, 0, 0, 0}, in0), moe_gw_bf16[i],     d0, 0);
                            d1 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, in0), moe_gw_bf16[i + 1], d1, 0);
                        }
                    } else {
#pragma nounroll
                        for (int i = 0; i < 16; i += 2) {
                            const int c = i << 7;
                            d0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c,       r, 0, 0, 0}, in0), v_bf16_ld_tnsr_b((int5){c,       0, 0, 0, 0}, in1), d0, 0);
                            d1 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, in0), v_bf16_ld_tnsr_b((int5){c + 128, 0, 0, 0, 0}, in1), d1, 0);
                        }
                    }
                    dot_v = moe_rsum64_l8((d0.v1 + d0.v2) + (d1.v1 + d1.v2), l8);
                } else {
                    float128 d0 = z128, d1 = z128;
                    if (n_rows_m4 >= 2) {
#pragma nounroll
                        for (int i = 0; i < 32; i += 4) {
                            const int c = i << 6;
                            const float128 x0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c,       r, 0, 0, 0}, in0), SW_LINEAR);
                            const float128 x1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, in0), SW_LINEAR);
                            d0 = v_f32_mac_x2_b(x0, moe_gw_f32[i + 0], moe_gw_f32[i + 1], d0, 0);
                            d1 = v_f32_mac_x2_b(x1, moe_gw_f32[i + 2], moe_gw_f32[i + 3], d1, 0);
                        }
                    } else {
#pragma nounroll
                        for (int i = 0; i < 32; i += 4) {
                            const int c = i << 6;
                            const float128 x0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c,       r, 0, 0, 0}, in0), SW_LINEAR);
                            const float128 x1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, in0), SW_LINEAR);
                            d0 = v_f32_mac_x2_b(x0, v_f32_ld_tnsr_b((int5){c,       0, 0, 0, 0}, in1), v_f32_ld_tnsr_b((int5){c + 64,  0, 0, 0, 0}, in1), d0, 0);
                            d1 = v_f32_mac_x2_b(x1, v_f32_ld_tnsr_b((int5){c + 128, 0, 0, 0, 0}, in1), v_f32_ld_tnsr_b((int5){c + 192, 0, 0, 0, 0}, in1), d1, 0);
                        }
                    }
                    dot_v = moe_rsum64_l8((d0.v1 + d0.v2) + (d1.v1 + d1.v2), l8);
                }
                sg_arr[0] = moe_sigmoid_1vec(dot_v);
            }
#pragma nounroll
            for (int tk = 0; tk < nb; ++tk) {
                MOE_M4_EMIT_ROW(r + tk, sg_arr[tk]);
            }
            r += nb;
        }
#undef MOE_M4_EMIT_ROW
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x20)
    if (mode == 5) {
        // ---- Mode 5 TURBO: Parallel bin_meta burst + 1-cycle empty-tail skip + 8-way topk_idx hidden behind copy! ----
        // Opt-in flags bit 6 = offset_tok_slots: writes (b0 * cap + idx) to out1 instead of idx (for zero-reset 2-bank decode!)
        const int b0             = p0;
        const int K              = p1;
        const int cap            = p2;
        const int use_bin_ids    = (flags >> 3) & 1;
        const int skip_zero_pad  = (flags >> 4) & 1;
        const int write_tok_slot = (flags >> 5) & 1;
        const int slot_base      = ((flags >> 6) & 1) ? (b0 * cap) : 0;
        if (K <= 0 || cap <= 0) return;

        const int total = K * cap;
        const int idx_beg = start[1];
        const int idx_end = (end[1] < total) ? end[1] : total;
        if (idx_beg >= idx_end) return;

        // Zero-udiv initial (k, slot) decomposition
        int k = 0;
        int slot = idx_beg;
        if ((cap & (cap - 1)) == 0) {
            int sh = 0;
            int tmp = cap;
            while (tmp > 1) { tmp >>= 1; ++sh; }
            k = idx_beg >> sh;
            slot = idx_beg & (cap - 1);
        } else {
#pragma nounroll
            while (slot >= cap) { slot -= cap; ++k; }
        }

        const bfloat128 zbf = (bfloat128)0;
        int cached_k = -1;
        int cur_b = 0;
        int cur_cnt = 0;
        int cur_eid = 0;

#pragma nounroll
        for (int idx = idx_beg; idx < idx_end; ) {
            int tok = -1;
            if (k != cached_k) {
                cached_k = k;
                cur_b = use_bin_ids
                    ? s_i32_ld_g((__global__ int*)gen_addr((int5){k, 0, 0, 0, 0}, in1))
                    : (b0 + k);
                // Issue cur_cnt, cur_eid, and initial tok IN PARALLEL (1 scalar RTT instead of 3 chained stalls!)
                cur_cnt = s_i32_ld_g((__global__ int*)gen_addr((int5){1, cur_b, 0, 0, 0}, bin_meta));
                if (write_tok_slot) {
                    cur_eid = s_i32_ld_g((__global__ int*)gen_addr((int5){0, cur_b, 0, 0, 0}, bin_meta));
                }
                const int raw_tok = s_i32_ld_g((__global__ int*)gen_addr((int5){2 + slot, cur_b, 0, 0, 0}, bin_meta));
                tok = (slot < cur_cnt) ? raw_tok : -1;
            } else {
                tok = (slot < cur_cnt)
                    ? s_i32_ld_g((__global__ int*)gen_addr((int5){2 + slot, cur_b, 0, 0, 0}, bin_meta))
                    : -1;
            }

            // 1-cycle fast empty-tail skip! At R=8, K=36, cap=8, skips 78% of all iterations instantly!
            if (slot >= cur_cnt && skip_zero_pad) {
                idx += (cap - slot);
                slot = 0;
                ++k;
                continue;
            }

            if (tok >= 0) {
                // 4-vector (512 BF16 = 1 KiB) unrolled copy -> 4 contiguous bursts cover all 2048 BF16!
#pragma nounroll
                for (int c = 0; c < 2048; c += 512) {
                    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c + 0,   tok, 0, 0, 0}, in0);
                    const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){c + 128, tok, 0, 0, 0}, in0);
                    const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){c + 256, tok, 0, 0, 0}, in0);
                    const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){c + 384, tok, 0, 0, 0}, in0);
                    v_bf16_st_tnsr((int5){c + 0,   idx, 0, 0, 0}, out0, v0);
                    v_bf16_st_tnsr((int5){c + 128, idx, 0, 0, 0}, out0, v1);
                    v_bf16_st_tnsr((int5){c + 256, idx, 0, 0, 0}, out0, v2);
                    v_bf16_st_tnsr((int5){c + 384, idx, 0, 0, 0}, out0, v3);
                }
                if (write_tok_slot) {
                    // Zero-SLM early-exit search for matching topk_idx[j, tok] == cur_eid (avg 3.5 loads, 0 SLM!)
                    int match_j = -1;
#pragma nounroll
                    for (int j = 0; j < 8; ++j) {
                        if (s_i32_ld_g((__global__ int*)gen_addr((int5){j, tok, 0, 0, 0}, in2)) == cur_eid) {
                            match_j = j;
                            break;
                        }
                    }
                    if (match_j >= 0) {
                        v_i32_st_tnsr_partial((int5){match_j, tok, 0, 0, 0}, out1, (int64)(slot_base + idx), 0, 0);
                    }
                }
            } else if (!skip_zero_pad) {
#pragma nounroll
                for (int c = 0; c < 2048; c += 128) {
                    v_bf16_st_tnsr((int5){c, idx, 0, 0, 0}, out0, zbf);
                }
            }

            ++idx;
            if (++slot == cap) { slot = 0; ++k; }
        }
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x40)
    if (mode == 6) {
        // ---- Mode 6 TURBO: Prefill `fin_whole` (4-tok batched + 4 KiB VLM-streamed HBM bursts!) & `R=8` Decode (`split_c=3` 24-TPC pure-VRF!) ----
        const int R               = (p0 > 0) ? p0 : get_dim_size(bin_meta, 1);
        const int split_c         = (p1 == 2 || p1 == 3 || p1 == 4 || p1 == 8) ? p1 : 1;
        const int do_finalize     = (flags >> 3) & 1;
        const int w_is_f32        = (flags >> 4) & 1;
        const int is_first_wave   = (flags >> 5) & 1;
        const int reset_tok_slots = ((flags >> 6) & 1) & (split_c == 1);
        const int zero_acc_on_fin = (flags >> 7) & 1;
        const int bank_filter     = (flags >> 8) & 3;  // 0: all fi>=0; 1: 0<=fi<p2; 2: fi>=p2 -> in0[fi-p2]; 3: fi>=p2 -> in0[fi]

        const int total_items = (split_c == 3) ? (R * 3) : (R * split_c);
        const int it_end = (end[1] < total_items) ? end[1] : total_items;
        if (start[1] >= it_end) return;

        const float64 z0 = 0.0f;
        const float128 z128 = {0.0f, 0.0f};
        const int64 neg1_v = (int64)-1;

        const uint64 l8 = read_lane_id_4b_b() & 7u;

        // Cache shared_gate_w[2048] ONCE per TPC in 4 KiB / 8 KiB VLM!
        if (do_finalize) {
            if (!w_is_f32) {
#pragma nounroll
                for (int i = 0; i < 16; ++i) {
                    moe_gw_bf16[i] = v_bf16_ld_tnsr_b((int5){i << 7, 0, 0, 0, 0}, in2);
                }
            } else {
#pragma nounroll
                for (int i = 0; i < 32; ++i) {
                    moe_gw_f32[i] = v_f32_ld_tnsr_b((int5){i << 6, 0, 0, 0, 0}, in2);
                }
            }
        }

        // Helper macro: compact zero-SLM 8-slot load + bank filtering!
#define MOE_LOAD_SLOTS_PAR(TOK_R, SL_ARR, WS_ARR, N_HIT) do {                                         \
            (N_HIT) = 0;                                                                              \
            _Pragma("nounroll")                                                                       \
            for (int j_ = 0; j_ < 8; ++j_) {                                                          \
                const int fi_ = s_i32_ld_g((__global__ int*)gen_addr((int5){j_, (TOK_R), 0, 0, 0}, bin_meta)); \
                const float wi_ = s_f32_ld_g((__global__ float*)gen_addr((int5){j_, (TOK_R), 0, 0, 0}, bin_w)); \
                int take_ = 0;                                                                        \
                int row_  = fi_;                                                                      \
                if (bank_filter == 0)      { take_ = (fi_ >= 0); }                                    \
                else if (bank_filter == 1) { take_ = (fi_ >= 0 && fi_ < p2); }                        \
                else if (bank_filter == 2) { take_ = (fi_ >= p2); row_ = fi_ - p2; }                  \
                else                       { take_ = (fi_ >= p2); }                                   \
                if (take_) { (SL_ARR)[(N_HIT)] = row_; (WS_ARR)[(N_HIT)] = wi_; ++(N_HIT); }          \
            }                                                                                         \
        } while (0)

        // =================================================================================================
        // FAST PATH A: Prefill `fin_whole` (split_c==1, is_first_wave==1, do_finalize==1, bank_filter==0, BF16 gate)
        //   - 4-token batched `s_gate` dot + 1-call Magic-FMA Deg-4 Remez sigmoid
        //   - Inverted `(h, c)` 4 KiB contiguous-burst HBM streams into 8 KiB VLM acc + 1-op interleaved BF16!
        // =================================================================================================
        if (split_c == 1 && is_first_wave && do_finalize && bank_filter == 0 && !w_is_f32) {
            int r = start[1];
            for (; r < it_end; ) {
                const int nb_exec = (it_end - r >= 4) ? 4 : (it_end - r);
                const int r0 = r;
                const int r1 = (nb_exec > 1) ? (r + 1) : r;
                const int r2 = (nb_exec > 2) ? (r + 2) : r;
                const int r3 = (nb_exec > 3) ? (r + 3) : r;
                float128 d0 = z128, d1 = z128, d2 = z128, d3 = z128;
#pragma nounroll
                for (int i = 0; i < 16; ++i) {
                    const int c = i << 7;
                    const bfloat128 wv = moe_gw_bf16[i];
                    d0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c, r0, 0, 0, 0}, in1), wv, d0, 0);
                    d1 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c, r1, 0, 0, 0}, in1), wv, d1, 0);
                    d2 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c, r2, 0, 0, 0}, in1), wv, d2, 0);
                    d3 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c, r3, 0, 0, 0}, in1), wv, d3, 0);
                }
                float64 q_pack;
                MOE_PACK_SUM4_TO_1(d0.v1 + d0.v2, d1.v1 + d1.v2, d2.v1 + d2.v2, d3.v1 + d3.v2, q_pack);
                const float64 sg_all = moe_sigmoid_1vec(moe_reduce16_l8(q_pack, l8));
                float64 sg_arr[4];
                sg_arr[0] = moe_rep_dg(sg_all, 0);
                sg_arr[1] = moe_rep_dg(sg_all, 1);
                sg_arr[2] = moe_rep_dg(sg_all, 2);
                sg_arr[3] = moe_rep_dg(sg_all, 3);

#pragma nounroll
                for (int tk = 0; tk < nb_exec; ++tk) {
                    const int rr = r + tk;
                    const float64 s_gate = sg_arr[tk];

                    // Zero-branch parallel load of all 8 (slot, weight) pairs BEFORE shared_dn burst (0 stalls, 0 double copy!)
                    int sl[8];
                    float ws[8];
#pragma nounroll
                    for (int j = 0; j < 8; ++j) {
                        sl[j] = s_i32_ld_g((__global__ int*)gen_addr((int5){j, rr, 0, 0, 0}, bin_meta));
                        ws[j] = s_f32_ld_g((__global__ float*)gen_addr((int5){j, rr, 0, 0, 0}, bin_w));
                    }
                    if (reset_tok_slots) {
                        v_i32_st_tnsr_partial((int5){0, rr, 0, 0, 0}, bin_meta, neg1_v, 7, 0);
                    }

                    // PURE-VRF `c += 1024` (8 x float128 = 16 VRF regs, 0 VLM spills, 0 NOPs, 2 KiB contiguous bursts/expert!)
#pragma nounroll
                    for (int c = 0; c < 2048; c += 1024) {
                        const bfloat128 s0 = v_bf16_ld_tnsr_b((int5){c + 0,   rr, 0, 0, 0}, cnt_out);
                        const bfloat128 s1 = v_bf16_ld_tnsr_b((int5){c + 128, rr, 0, 0, 0}, cnt_out);
                        const bfloat128 s2 = v_bf16_ld_tnsr_b((int5){c + 256, rr, 0, 0, 0}, cnt_out);
                        const bfloat128 s3 = v_bf16_ld_tnsr_b((int5){c + 384, rr, 0, 0, 0}, cnt_out);
                        const bfloat128 s4 = v_bf16_ld_tnsr_b((int5){c + 512, rr, 0, 0, 0}, cnt_out);
                        const bfloat128 s5 = v_bf16_ld_tnsr_b((int5){c + 640, rr, 0, 0, 0}, cnt_out);
                        const bfloat128 s6 = v_bf16_ld_tnsr_b((int5){c + 768, rr, 0, 0, 0}, cnt_out);
                        const bfloat128 s7 = v_bf16_ld_tnsr_b((int5){c + 896, rr, 0, 0, 0}, cnt_out);
                        float128 a0 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(s0), s_gate, s_gate);
                        float128 a1 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(s1), s_gate, s_gate);
                        float128 a2 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(s2), s_gate, s_gate);
                        float128 a3 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(s3), s_gate, s_gate);
                        float128 a4 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(s4), s_gate, s_gate);
                        float128 a5 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(s5), s_gate, s_gate);
                        float128 a6 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(s6), s_gate, s_gate);
                        float128 a7 = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(s7), s_gate, s_gate);
#pragma nounroll
                        for (int h = 0; h < 8; ++h) {
                            const int fi = sl[h];
                            if (fi < 0) continue;
                            const float64 wv = (float64)ws[h];
                            const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c + 0,   fi, 0, 0, 0}, in0);
                            const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c + 128, fi, 0, 0, 0}, in0);
                            const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){c + 256, fi, 0, 0, 0}, in0);
                            const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){c + 384, fi, 0, 0, 0}, in0);
                            const bfloat128 b4 = v_bf16_ld_tnsr_b((int5){c + 512, fi, 0, 0, 0}, in0);
                            const bfloat128 b5 = v_bf16_ld_tnsr_b((int5){c + 640, fi, 0, 0, 0}, in0);
                            const bfloat128 b6 = v_bf16_ld_tnsr_b((int5){c + 768, fi, 0, 0, 0}, in0);
                            const bfloat128 b7 = v_bf16_ld_tnsr_b((int5){c + 896, fi, 0, 0, 0}, in0);
                            a0 = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(b0), wv, wv, a0, 0);
                            a1 = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(b1), wv, wv, a1, 0);
                            a2 = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(b2), wv, wv, a2, 0);
                            a3 = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(b3), wv, wv, a3, 0);
                            a4 = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(b4), wv, wv, a4, 0);
                            a5 = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(b5), wv, wv, a5, 0);
                            a6 = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(b6), wv, wv, a6, 0);
                            a7 = v_f32_mac_x2_b(v_convert_bf16_to_f32_all_b(b7), wv, wv, a7, 0);
                        }
                        v_bf16_st_tnsr((int5){c + 0,   rr, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(a0));
                        v_bf16_st_tnsr((int5){c + 128, rr, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(a1));
                        v_bf16_st_tnsr((int5){c + 256, rr, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(a2));
                        v_bf16_st_tnsr((int5){c + 384, rr, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(a3));
                        v_bf16_st_tnsr((int5){c + 512, rr, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(a4));
                        v_bf16_st_tnsr((int5){c + 640, rr, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(a5));
                        v_bf16_st_tnsr((int5){c + 768, rr, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(a6));
                        v_bf16_st_tnsr((int5){c + 896, rr, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(a7));
                    }
                }
                r += nb_exec;
            }
            return;
        }

        // =================================================================================================
        // FAST PATH B: General & `R=8` Decode (`split_c in {1, 2, 3, 4, 8}`, `bank_filter in {0..3}`,
        //              1-op HW `convert_float128_to_bfloat128(SW_LINEAR)` + `v_f32_mac_x2_b` + pure-VRF small chunks!)
        // =================================================================================================
        const int c_shift = (split_c == 8) ? 3 : (split_c == 4) ? 2 : (split_c == 2) ? 1 : 0;
        const int c_mask  = split_c - 1;
        const int c_chunk_pow2 = 2048 >> c_shift;

        int prev_r = -1;
        float64 cached_sg = z0;

#pragma nounroll
        for (int item = start[1]; item < it_end; ++item) {
            int r, c_beg, c_end;
            if (split_c == 3) {
                r = (int)(((unsigned int)item * 21846u) >> 16);
                const int cp = item - r * 3;
                c_beg = (cp == 0) ? 0   : (cp == 1) ? 768  : 1408;
                c_end = (cp == 0) ? 768 : (cp == 1) ? 1408 : 2048;
            } else {
                r = item >> c_shift;
                const int cp = item & c_mask;
                c_beg = cp * c_chunk_pow2;
                c_end = c_beg + c_chunk_pow2;
            }
            int sl[8];
            float ws[8];
            int n_hit = 0;
            MOE_LOAD_SLOTS_PAR(r, sl, ws, n_hit);
            if (reset_tok_slots && n_hit > 0) {
                v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, bin_meta, neg1_v, 7, 0);
            }

            if (n_hit == 0 && !do_finalize && !is_first_wave) continue;

            float64 s_gate = z0;
            if (do_finalize) {
                if (r == prev_r) {
                    s_gate = cached_sg;
                } else {
                    float128 d0 = z128;
                    if (!w_is_f32) {
#pragma nounroll
                        for (int i = 0; i < 16; ++i) {
                            d0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){i << 7, r, 0, 0, 0}, in1), moe_gw_bf16[i], d0, 0);
                        }
                    } else {
#pragma nounroll
                        for (int i = 0; i < 32; i += 2) {
                            const float128 x0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){i << 6, r, 0, 0, 0}, in1), SW_LINEAR);
                            d0 = v_f32_mac_x2_b(x0, moe_gw_f32[i + 0], moe_gw_f32[i + 1], d0, 0);
                        }
                    }
                    s_gate = moe_sigmoid_1vec(moe_rsum64_l8(d0.v1 + d0.v2, l8));
                    prev_r = r;
                    cached_sg = s_gate;
                }
            }

            // PURE-VRF `c += 256` (2 x float128 = 4 VRF regs, 0 VLM!) + `c += 128` tail for split_c==3 (640)!
            int c = c_beg;
#pragma nounroll
            for (; c + 255 < c_end; c += 256) {
                float128 a0 = z128, a1 = z128;
                if (!is_first_wave) {
                    a0 = (float128){v_f32_ld_tnsr_b((int5){c + 0,   r, 0, 0, 0}, out1), v_f32_ld_tnsr_b((int5){c + 64,  r, 0, 0, 0}, out1)};
                    a1 = (float128){v_f32_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, out1), v_f32_ld_tnsr_b((int5){c + 192, r, 0, 0, 0}, out1)};
                }
                if (do_finalize) {
                    const float128 s0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c + 0,   r, 0, 0, 0}, cnt_out), SW_LINEAR);
                    const float128 s1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, cnt_out), SW_LINEAR);
                    a0 = v_f32_mac_x2_b(s0, s_gate, s_gate, a0, 0);
                    a1 = v_f32_mac_x2_b(s1, s_gate, s_gate, a1, 0);
                }
#pragma nounroll
                for (int h = 0; h < n_hit; ++h) {
                    const int fi = sl[h];
                    const float64 wv = (float64)ws[h];
                    const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c + 0,   fi, 0, 0, 0}, in0);
                    const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c + 128, fi, 0, 0, 0}, in0);
                    a0 = v_f32_mac_x2_b(convert_bfloat128_to_float128(b0, SW_LINEAR), wv, wv, a0, 0);
                    a1 = v_f32_mac_x2_b(convert_bfloat128_to_float128(b1, SW_LINEAR), wv, wv, a1, 0);
                }
                if (do_finalize) {
                    v_bf16_st_tnsr((int5){c + 0,   r, 0, 0, 0}, out0, convert_float128_to_bfloat128(a0, SW_LINEAR));
                    v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, out0, convert_float128_to_bfloat128(a1, SW_LINEAR));
                    if (!is_first_wave && zero_acc_on_fin) {
                        v_f32_st_tnsr((int5){c + 0,   r, 0, 0, 0}, out1, z0);
                        v_f32_st_tnsr((int5){c + 64,  r, 0, 0, 0}, out1, z0);
                        v_f32_st_tnsr((int5){c + 128, r, 0, 0, 0}, out1, z0);
                        v_f32_st_tnsr((int5){c + 192, r, 0, 0, 0}, out1, z0);
                    }
                } else {
                    v_f32_st_tnsr((int5){c + 0,   r, 0, 0, 0}, out1, a0.v1);
                    v_f32_st_tnsr((int5){c + 64,  r, 0, 0, 0}, out1, a0.v2);
                    v_f32_st_tnsr((int5){c + 128, r, 0, 0, 0}, out1, a1.v1);
                    v_f32_st_tnsr((int5){c + 192, r, 0, 0, 0}, out1, a1.v2);
                }
            }
#pragma nounroll
            for (; c < c_end; c += 128) {
                float128 a0 = z128;
                if (!is_first_wave) {
                    a0 = (float128){v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, out1), v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, out1)};
                }
                if (do_finalize) {
                    a0 = v_f32_mac_x2_b(convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, cnt_out), SW_LINEAR), s_gate, s_gate, a0, 0);
                }
#pragma nounroll
                for (int h = 0; h < n_hit; ++h) {
                    const int fi = sl[h];
                    const float64 wv = (float64)ws[h];
                    a0 = v_f32_mac_x2_b(convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, fi, 0, 0, 0}, in0), SW_LINEAR), wv, wv, a0, 0);
                }
                if (do_finalize) {
                    v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out0, convert_float128_to_bfloat128(a0, SW_LINEAR));
                    if (!is_first_wave && zero_acc_on_fin) {
                        v_f32_st_tnsr((int5){c,      r, 0, 0, 0}, out1, z0);
                        v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, out1, z0);
                    }
                } else {
                    v_f32_st_tnsr((int5){c,      r, 0, 0, 0}, out1, a0.v1);
                    v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, out1, a0.v2);
                }
            }
        }
#undef MOE_LOAD_SLOTS_PAR
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x80)
    if (mode == 7) {
        // ---- Mode 7 TURBO: R=1 16-TPC sum8 + shared_finalize with Magic-FMA Deg-4 Remez sigmoid & `v_f32_mac_x2_b`! ----
        const int w_is_f32 = (flags >> 3) & 1;
        const float128 z128 = {0.0f, 0.0f};
        const uint64 l8 = read_lane_id_4b_b() & 7u;

        float w7_s[8];
#pragma nounroll
        for (int j = 0; j < 8; ++j) {
            w7_s[j] = s_f32_ld_g((__global__ float*)gen_addr((int5){j, 0, 0, 0, 0}, in1));
        }

        float128 d0 = z128;
        if (!w_is_f32) {
#pragma nounroll
            for (int c = 0; c < 2048; c += 128) {
                d0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, in2),
                                        v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, bin_meta), d0, 0);
            }
        } else {
#pragma nounroll
            for (int c = 0; c < 2048; c += 128) {
                const float128 x0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, in2), SW_LINEAR);
                d0 = v_f32_mac_x2_b(x0, v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, bin_meta), v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, bin_meta), d0, 0);
            }
        }
        const float64 s_gate = moe_sigmoid_1vec(moe_rsum64_l8(d0.v1 + d0.v2, l8));

        const int ct_end = (end[1] < 16) ? end[1] : 16;
#pragma nounroll
        for (int ct = start[1]; ct < ct_end; ++ct) {
            const int c = ct << 7;
            const float128 sf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, bin_w));
            float128 a0 = v_f32_mul_x2_b(sf, s_gate, s_gate);
#pragma nounroll
            for (int j = 0; j < 8; ++j) {
                const float64 wa = (float64)w7_s[j];
                const float128 ra = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, j, 0, 0, 0}, in0));
                a0 = v_f32_mac_x2_b(ra, wa, wa, a0, 0);
            }
            v_bf16_st_tnsr((int5){c, 0, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b(a0));
        }
        return;
    }
#endif
}
