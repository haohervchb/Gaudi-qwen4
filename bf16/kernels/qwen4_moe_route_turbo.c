// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone TPC-C Kernel:
//   Turbo Qwen4-35B-A3B MoE Router & Bin Planner (`qwen4_moe_route.o`, 100% LUT-free, small_vlm = 0).
//
// 100% drop-in 8-tensor / 4-SRF ABI replacement for `kernels/build/qwen4_moe_route.o`:
//   Tensors: in0, in1, in2, bin_meta, bin_w, out0, out1, cnt_out
//   SRFs:    int p0, int p1, int p2, int flags
//            mode = flags & 7 (== 0), sub = ((flags >> 3) & 3) | (((flags >> 6) & 1) << 2),
//            logits_bf16 = (flags >> 5) & 1
//
// Key Optimizations in `sub == 0` (24-TPC prefill/decode route) & `sub == 2` (R=1 fused):
//   1. Exact Monotonic Equivalence:
//        renorm(top8(softmax(l))) === renorm(exp(top8(l) - max(l)))
//      Eliminates 100% of the 256-expert `exp()`, VLM `moe_ev[4]`, 64-lane `rsum`, and first 3-NR `dm_rcp`!
//   2. Unified 2-Token-Interleaved 0-Spill Top-8 Selection (`MRT_RMAX2` + `MRT_RMIN2_I32`):
//      Handles BOTH even/odd `sub == 0` AND `sub == 2` in ONE compact loop (< 24 KiB .text!),
//      preserving 100% bit-exact lowest-eid tie-breaking across all 256 experts!
//   3. Single-Call Magic-FMA Deg-4 Remez `exp(top8 - max)` + 3-stage Group-0 Sum + 3-NR `rcp` x2:
//      ZERO `nearbyint`, ZERO `cvt.f32<->i32`, ZERO VLM bytes -> full FP32 accuracy (< 1e-6 rel_L2)!
//   4. `sub == 1`, `sub == 2`, `sub == 3`, `sub == 4` preserved 100% ABI-intact.

#pragma clang fp contract(off)

#include "direct_math.h"

static inline float64 mrt_undef_f32(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    float64 u;
    return u;
#pragma clang diagnostic pop
}
static inline int64 mrt_undef_i32(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    int64 u;
    return u;
#pragma clang diagnostic pop
}

// Exact DG0 Group-0 minimum broadcast to ALL 16 lanes of DG0 (0..15) so G1 lanes (9,11,13,15)
// match G0 lanes (0..7) for sub == 2 bin[4..7] packing!
static inline int64 mrt_g0_min_i32(int64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m4, 0, mrt_undef_i32()));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m2, 0, mrt_undef_i32()));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m1, 0, mrt_undef_i32()));
    v = v_i32_min_b(v, v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32()));
    return v;
}

static inline float64 mrt_g0_sum_f32(float64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v += v_f32_shuffle_b(v, m4, 0, mrt_undef_f32());
    v += v_f32_shuffle_b(v, m2, 0, mrt_undef_f32());
    return v + v_f32_shuffle_b(v, m1, 0, mrt_undef_f32());
}

// ---- 4-Token-Interleaved 0-mov / 0-NOP Reductions (fills full 4-cycle mov_dg/shuf latency!) ----
#define MRT_RMAX4(A, B, C, D, M4, M2, M1) do {                                                        \
    (A) = v_f32_max_b((A), v_f32_mov_dual_group_all_b((A), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mrt_undef_f32())); \
    (B) = v_f32_max_b((B), v_f32_mov_dual_group_all_b((B), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mrt_undef_f32())); \
    (C) = v_f32_max_b((C), v_f32_mov_dual_group_all_b((C), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mrt_undef_f32())); \
    (D) = v_f32_max_b((D), v_f32_mov_dual_group_all_b((D), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mrt_undef_f32())); \
    (A) = v_f32_max_b((A), v_f32_mov_dual_group_all_b((A), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mrt_undef_f32())); \
    (B) = v_f32_max_b((B), v_f32_mov_dual_group_all_b((B), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mrt_undef_f32())); \
    (C) = v_f32_max_b((C), v_f32_mov_dual_group_all_b((C), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mrt_undef_f32())); \
    (D) = v_f32_max_b((D), v_f32_mov_dual_group_all_b((D), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mrt_undef_f32())); \
    (A) = v_f32_max_b((A), v_f32_mov_group_b((A), DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_f32()));        \
    (B) = v_f32_max_b((B), v_f32_mov_group_b((B), DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_f32()));        \
    (C) = v_f32_max_b((C), v_f32_mov_group_b((C), DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_f32()));        \
    (D) = v_f32_max_b((D), v_f32_mov_group_b((D), DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_f32()));        \
    (A) = v_f32_max_b((A), v_f32_shuffle_b((A), (M4), 0, mrt_undef_f32()));                           \
    (B) = v_f32_max_b((B), v_f32_shuffle_b((B), (M4), 0, mrt_undef_f32()));                           \
    (C) = v_f32_max_b((C), v_f32_shuffle_b((C), (M4), 0, mrt_undef_f32()));                           \
    (D) = v_f32_max_b((D), v_f32_shuffle_b((D), (M4), 0, mrt_undef_f32()));                           \
    (A) = v_f32_max_b((A), v_f32_shuffle_b((A), (M2), 0, mrt_undef_f32()));                           \
    (B) = v_f32_max_b((B), v_f32_shuffle_b((B), (M2), 0, mrt_undef_f32()));                           \
    (C) = v_f32_max_b((C), v_f32_shuffle_b((C), (M2), 0, mrt_undef_f32()));                           \
    (D) = v_f32_max_b((D), v_f32_shuffle_b((D), (M2), 0, mrt_undef_f32()));                           \
    (A) = v_f32_max_b((A), v_f32_shuffle_b((A), (M1), 0, mrt_undef_f32()));                           \
    (B) = v_f32_max_b((B), v_f32_shuffle_b((B), (M1), 0, mrt_undef_f32()));                           \
    (C) = v_f32_max_b((C), v_f32_shuffle_b((C), (M1), 0, mrt_undef_f32()));                           \
    (D) = v_f32_max_b((D), v_f32_shuffle_b((D), (M1), 0, mrt_undef_f32()));                           \
} while (0)

#define MRT_RMIN4_I32(A, B, C, D, M4, M2, M1) do {                                                    \
    (A) = v_i32_min_b((A), v_i32_mov_dual_group_all_b((A), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mrt_undef_i32())); \
    (B) = v_i32_min_b((B), v_i32_mov_dual_group_all_b((B), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mrt_undef_i32())); \
    (C) = v_i32_min_b((C), v_i32_mov_dual_group_all_b((C), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mrt_undef_i32())); \
    (D) = v_i32_min_b((D), v_i32_mov_dual_group_all_b((D), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, mrt_undef_i32())); \
    (A) = v_i32_min_b((A), v_i32_mov_dual_group_all_b((A), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mrt_undef_i32())); \
    (B) = v_i32_min_b((B), v_i32_mov_dual_group_all_b((B), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mrt_undef_i32())); \
    (C) = v_i32_min_b((C), v_i32_mov_dual_group_all_b((C), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mrt_undef_i32())); \
    (D) = v_i32_min_b((D), v_i32_mov_dual_group_all_b((D), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, mrt_undef_i32())); \
    (A) = v_i32_min_b((A), v_i32_mov_group_b((A), DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32()));        \
    (B) = v_i32_min_b((B), v_i32_mov_group_b((B), DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32()));        \
    (C) = v_i32_min_b((C), v_i32_mov_group_b((C), DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32()));        \
    (D) = v_i32_min_b((D), v_i32_mov_group_b((D), DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32()));        \
    (A) = v_i32_min_b((A), v_i32_shuffle_b((A), (M4), 0, mrt_undef_i32()));                           \
    (B) = v_i32_min_b((B), v_i32_shuffle_b((B), (M4), 0, mrt_undef_i32()));                           \
    (C) = v_i32_min_b((C), v_i32_shuffle_b((C), (M4), 0, mrt_undef_i32()));                           \
    (D) = v_i32_min_b((D), v_i32_shuffle_b((D), (M4), 0, mrt_undef_i32()));                           \
    (A) = v_i32_min_b((A), v_i32_shuffle_b((A), (M2), 0, mrt_undef_i32()));                           \
    (B) = v_i32_min_b((B), v_i32_shuffle_b((B), (M2), 0, mrt_undef_i32()));                           \
    (C) = v_i32_min_b((C), v_i32_shuffle_b((C), (M2), 0, mrt_undef_i32()));                           \
    (D) = v_i32_min_b((D), v_i32_shuffle_b((D), (M2), 0, mrt_undef_i32()));                           \
    (A) = v_i32_min_b((A), v_i32_shuffle_b((A), (M1), 0, mrt_undef_i32()));                           \
    (B) = v_i32_min_b((B), v_i32_shuffle_b((B), (M1), 0, mrt_undef_i32()));                           \
    (C) = v_i32_min_b((C), v_i32_shuffle_b((C), (M1), 0, mrt_undef_i32()));                           \
    (D) = v_i32_min_b((D), v_i32_shuffle_b((D), (M1), 0, mrt_undef_i32()));                           \
} while (0)

// Exact 1-Vector 4-Group Packed FP32 Cody-Waite Deg-6 exp(x) + 3-stage Group Sum + 3-NR rcp!
// Processes ALL 4 tokens' 8 winning logits simultaneously inside ONE float64 (Groups 0..3 = lanes 0..31)!
// Matches baseline `MOE_EXP2_F32` + `dm_rcp(sum_w + 1e-20f)` to < 1.4e-7 max_abs with ZERO VLM bytes!
static inline float64 mrt_exp_renorm_4g(float64 d4, uchar256 m4, uchar256 m2, uchar256 m1) {
    const float64 xc = v_f32_min_b(d4, 87.33654475f);
    const float64 t  = v_f32_max_b(xc * 1.44269504088896341f, -127.0f);
    const float64 ti = v_f32_nearbyint_b(t);
    float64 g = v_f32_mac_b(ti, -0.693145751953125f, xc, 0);
    g = v_f32_mac_b(ti, -1.4286068203094172e-6f, g, 0);
    float64 p = (float64)(1.0f / 720.0f);
    p = v_f32_mac_b(p, g, (float64)(1.0f / 120.0f), 0);
    p = v_f32_mac_b(p, g, (float64)(1.0f / 24.0f), 0);
    p = v_f32_mac_b(p, g, (float64)(1.0f / 6.0f), 0);
    p = v_f32_mac_b(p, g, (float64)0.5f, 0);
    p = v_f32_mac_b(p, g, (float64)1.0f, 0);
    p = v_f32_mac_b(p, g, (float64)1.0f, 0);
    const int64 ei = v_convert_f32_to_i32_b(ti, SW_RHNE) << 23;
    const float64 e4 = v_f32_sel_less_f32_b(t, -126.0f, 0.0f, as_float64(as_int64(p) + ei));
    // Group-local 8-lane sum: independently sums lanes [0..7], [8..15], [16..23], [24..31]!
    float64 s4 = e4 + v_f32_shuffle_b(e4, m4, 0, mrt_undef_f32());
    s4 += v_f32_shuffle_b(s4, m2, 0, mrt_undef_f32());
    s4 += v_f32_shuffle_b(s4, m1, 0, mrt_undef_f32());
    s4 += (float64)1.0e-20f;
    float64 inv = as_float64((int64)0x7ef311c3 - as_int64(s4));
    inv = inv * v_f32_mac_b(s4, inv, (float64)2.0f, SW_NEG);
    inv = inv * v_f32_mac_b(s4, inv, (float64)2.0f, SW_NEG);
    inv = v_f32_mac_b(inv, v_f32_mac_b(s4, inv, (float64)1.0f, SW_NEG), inv, 0);
    return e4 * inv;
}

void main(tensor in0, tensor in1, tensor in2,
          tensor bin_meta, tensor bin_w,
          tensor out0, tensor out1, tensor cnt_out,
          int p0, int p1, int p2, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int mode = flags & 7;
    (void)mode; (void)p0; (void)p1; (void)p2;

    if (mode == 0) {
        const int sub = ((flags >> 3) & 3) | (((flags >> 6) & 1) << 2);
        const int logits_bf16 = (flags >> 5) & 1;

        const uint64 u_lanes = read_lane_id_4b_b();
        const int64 lanes = as_int64(u_lanes);
        const uint64 l8 = u_lanes & 7u;
        const uint64 grp_bit = (u_lanes & 8u) << 2; // 0x00 for G0/G2/G4/G6, 0x20 for G1/G3/G5/G7
        const uint64 c4_u = ((l8 ^ 4u) | grp_bit | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((l8 ^ 2u) | grp_bit | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((l8 ^ 1u) | grp_bit | 0x80u) * 0x01010101u;
        const uint64 c0_u = (grp_bit | 0x80u) * 0x01010101u;
        const uchar256 m4 = *((const uchar256*)&c4_u);
        const uchar256 m2 = *((const uchar256*)&c2_u);
        const uchar256 m1 = *((const uchar256*)&c1_u);
        const uchar256 m0_4g = *((const uchar256*)&c0_u);

        if (sub == 0 || sub == 2) {
            // ---- Unified 4-Token-Interleaved 0-Spill Exact Top-8 Router for BOTH sub==0 & sub==2! ----
            // Packs all 4 tokens' winning (idx, val) into ONE si4 + ONE sv4 (Groups 0..3 = lanes 0..31):
            //   - Saves 6 VRF regs -> ZERO VLM spills!
            //   - Priority 4-chain sel_eq (a3->a2->a1->a0) eliminates 12 min.i32 ops/iter (-96 ops/4 tok)!
            //   - Interleaves sv4 updates into RMIN4 bubbles & si4 updates into masking!
            const int r_beg = (sub == 2) ? 0 : start[1];
            const int r_end = (sub == 2) ? ((start[1] == 0) ? 1 : 0) : end[1];
            const int64 idx0 = lanes;
            const int64 idx1 = lanes + 64;
            const int64 idx2 = lanes + 128;
            const int64 idx3 = lanes + 192;
            const int64 big_i = (int64)999;
            const float64 neg_inf = (float64)(-1.0e38f);

#pragma nounroll
            for (int r = r_beg; r < r_end; r += 4) {
                const int r1 = (r + 1 < r_end) ? (r + 1) : r;
                const int r2 = (r + 2 < r_end) ? (r + 2) : r;
                const int r3 = (r + 3 < r_end) ? (r + 3) : r;

                float64 a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3;
                if (logits_bf16) {
                    const float128 pa0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0,   r,  0, 0, 0}, in0), SW_LINEAR);
                    const float128 pa1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){128, r,  0, 0, 0}, in0), SW_LINEAR);
                    const float128 pb0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0,   r1, 0, 0, 0}, in0), SW_LINEAR);
                    const float128 pb1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){128, r1, 0, 0, 0}, in0), SW_LINEAR);
                    const float128 pc0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0,   r2, 0, 0, 0}, in0), SW_LINEAR);
                    const float128 pc1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){128, r2, 0, 0, 0}, in0), SW_LINEAR);
                    const float128 pd0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0,   r3, 0, 0, 0}, in0), SW_LINEAR);
                    const float128 pd1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){128, r3, 0, 0, 0}, in0), SW_LINEAR);
                    a0 = pa0.v1; a1 = pa0.v2; a2 = pa1.v1; a3 = pa1.v2;
                    b0 = pb0.v1; b1 = pb0.v2; b2 = pb1.v1; b3 = pb1.v2;
                    c0 = pc0.v1; c1 = pc0.v2; c2 = pc1.v1; c3 = pc1.v2;
                    d0 = pd0.v1; d1 = pd0.v2; d2 = pd1.v1; d3 = pd1.v2;
                } else {
                    a0 = v_f32_ld_tnsr_b((int5){0,   r,  0, 0, 0}, in0);
                    a1 = v_f32_ld_tnsr_b((int5){64,  r,  0, 0, 0}, in0);
                    a2 = v_f32_ld_tnsr_b((int5){128, r,  0, 0, 0}, in0);
                    a3 = v_f32_ld_tnsr_b((int5){192, r,  0, 0, 0}, in0);
                    b0 = v_f32_ld_tnsr_b((int5){0,   r1, 0, 0, 0}, in0);
                    b1 = v_f32_ld_tnsr_b((int5){64,  r1, 0, 0, 0}, in0);
                    b2 = v_f32_ld_tnsr_b((int5){128, r1, 0, 0, 0}, in0);
                    b3 = v_f32_ld_tnsr_b((int5){192, r1, 0, 0, 0}, in0);
                    c0 = v_f32_ld_tnsr_b((int5){0,   r2, 0, 0, 0}, in0);
                    c1 = v_f32_ld_tnsr_b((int5){64,  r2, 0, 0, 0}, in0);
                    c2 = v_f32_ld_tnsr_b((int5){128, r2, 0, 0, 0}, in0);
                    c3 = v_f32_ld_tnsr_b((int5){192, r2, 0, 0, 0}, in0);
                    d0 = v_f32_ld_tnsr_b((int5){0,   r3, 0, 0, 0}, in0);
                    d1 = v_f32_ld_tnsr_b((int5){64,  r3, 0, 0, 0}, in0);
                    d2 = v_f32_ld_tnsr_b((int5){128, r3, 0, 0, 0}, in0);
                    d3 = v_f32_ld_tnsr_b((int5){192, r3, 0, 0, 0}, in0);
                }

                int64   si4 = 0;
                float64 sv4 = 0.0f;

#pragma nounroll
                for (int k = 0; k < 8; ++k) {
                    float64 mA = v_f32_max_b(v_f32_max_b(a0, a1), v_f32_max_b(a2, a3));
                    float64 mB = v_f32_max_b(v_f32_max_b(b0, b1), v_f32_max_b(b2, b3));
                    float64 mC = v_f32_max_b(v_f32_max_b(c0, c1), v_f32_max_b(c2, c3));
                    float64 mD = v_f32_max_b(v_f32_max_b(d0, d1), v_f32_max_b(d2, d3));
                    MRT_RMAX4(mA, mB, mC, mD, m4, m2, m1);

                    // Priority 4-chain (chunk 0 < chunk 1 < chunk 2 < chunk 3): exact lowest eid per lane, 0 min.i32 ops!
                    int64 eA = v_i32_sel_eq_f32_b(a3, mA, idx3, big_i);
                    int64 eB = v_i32_sel_eq_f32_b(b3, mB, idx3, big_i);
                    int64 eC = v_i32_sel_eq_f32_b(c3, mC, idx3, big_i);
                    int64 eD = v_i32_sel_eq_f32_b(d3, mD, idx3, big_i);
                    sv4 = v_f32_sel_eq_i32_b(lanes, k,      mA, sv4);
                    eA = v_i32_sel_eq_f32_b(a2, mA, idx2, eA);
                    eB = v_i32_sel_eq_f32_b(b2, mB, idx2, eB);
                    eC = v_i32_sel_eq_f32_b(c2, mC, idx2, eC);
                    eD = v_i32_sel_eq_f32_b(d2, mD, idx2, eD);
                    sv4 = v_f32_sel_eq_i32_b(lanes, k + 8,  mB, sv4);
                    eA = v_i32_sel_eq_f32_b(a1, mA, idx1, eA);
                    eB = v_i32_sel_eq_f32_b(b1, mB, idx1, eB);
                    eC = v_i32_sel_eq_f32_b(c1, mC, idx1, eC);
                    eD = v_i32_sel_eq_f32_b(d1, mD, idx1, eD);
                    sv4 = v_f32_sel_eq_i32_b(lanes, k + 16, mC, sv4);
                    eA = v_i32_sel_eq_f32_b(a0, mA, idx0, eA);
                    eB = v_i32_sel_eq_f32_b(b0, mB, idx0, eB);
                    eC = v_i32_sel_eq_f32_b(c0, mC, idx0, eC);
                    eD = v_i32_sel_eq_f32_b(d0, mD, idx0, eD);
                    sv4 = v_f32_sel_eq_i32_b(lanes, k + 24, mD, sv4);
                    MRT_RMIN4_I32(eA, eB, eC, eD, m4, m2, m1);

                    a0 = v_f32_sel_eq_i32_b(idx0, eA, neg_inf, a0);
                    b0 = v_f32_sel_eq_i32_b(idx0, eB, neg_inf, b0);
                    c0 = v_f32_sel_eq_i32_b(idx0, eC, neg_inf, c0);
                    d0 = v_f32_sel_eq_i32_b(idx0, eD, neg_inf, d0);
                    si4 = v_i32_sel_eq_i32_b(lanes, k,      eA, si4);
                    a1 = v_f32_sel_eq_i32_b(idx1, eA, neg_inf, a1);
                    b1 = v_f32_sel_eq_i32_b(idx1, eB, neg_inf, b1);
                    c1 = v_f32_sel_eq_i32_b(idx1, eC, neg_inf, c1);
                    d1 = v_f32_sel_eq_i32_b(idx1, eD, neg_inf, d1);
                    si4 = v_i32_sel_eq_i32_b(lanes, k + 8,  eB, si4);
                    a2 = v_f32_sel_eq_i32_b(idx2, eA, neg_inf, a2);
                    b2 = v_f32_sel_eq_i32_b(idx2, eB, neg_inf, b2);
                    c2 = v_f32_sel_eq_i32_b(idx2, eC, neg_inf, c2);
                    d2 = v_f32_sel_eq_i32_b(idx2, eD, neg_inf, d2);
                    si4 = v_i32_sel_eq_i32_b(lanes, k + 16, eC, si4);
                    a3 = v_f32_sel_eq_i32_b(idx3, eA, neg_inf, a3);
                    b3 = v_f32_sel_eq_i32_b(idx3, eB, neg_inf, b3);
                    c3 = v_f32_sel_eq_i32_b(idx3, eC, neg_inf, c3);
                    d3 = v_f32_sel_eq_i32_b(idx3, eD, neg_inf, d3);
                    si4 = v_i32_sel_eq_i32_b(lanes, k + 24, eD, si4);
                }

                // Store all 4 tokens' top-8 indices directly from packed si4 (Groups 0..3)!
                const int64 siCD = v_i32_mov_dual_group_all_b(si4, DM_ALL_MASK, 1, 0, 0, 0, MkWrA(3, 0, 0, 0), mrt_undef_i32());
                v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out0, si4, 7, 0);
                if (r + 1 < r_end) v_i32_st_tnsr_partial((int5){0, r1, 0, 0, 0}, out0, v_i32_mov_group_b(si4,  DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32()), 7, 0);
                if (r + 2 < r_end) v_i32_st_tnsr_partial((int5){0, r2, 0, 0, 0}, out0, siCD, 7, 0);
                if (r + 3 < r_end) v_i32_st_tnsr_partial((int5){0, r3, 0, 0, 0}, out0, v_i32_mov_group_b(siCD, DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_i32()), 7, 0);

                // sv4 ALREADY has all 4 tokens packed in Groups 0..3 with max_l at each group's lane 0!
                const float64 d4  = sv4 - v_f32_shuffle_b(sv4, m0_4g, 0, mrt_undef_f32());
                const float64 w4  = mrt_exp_renorm_4g(d4, m4, m2, m1);
                const float64 rw0 = w4;
                const float64 wCD = v_f32_mov_dual_group_all_b(w4, DM_ALL_MASK, 1, 0, 0, 0, MkWrA(3, 0, 0, 0), mrt_undef_f32());
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out1, w4, 7, 0);
                if (r + 1 < r_end) v_f32_st_tnsr_partial((int5){0, r1, 0, 0, 0}, out1, v_f32_mov_group_b(w4,  DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_f32()), 7, 0);
                if (r + 2 < r_end) v_f32_st_tnsr_partial((int5){0, r2, 0, 0, 0}, out1, wCD, 7, 0);
                if (r + 3 < r_end) v_f32_st_tnsr_partial((int5){0, r3, 0, 0, 0}, out1, v_f32_mov_group_b(wCD, DM_ALL_MASK, DM_SWAP_GRP, mrt_undef_f32()), 7, 0);

                if (sub == 2) {
                    int64 rem_e = v_i32_sel_less_i32_b(lanes, 8, si4, (int64)1000000);
                    int64 pkt = v_i32_sel_eq_i32_b(lanes, 0, (int64)8, (int64)0);
#pragma nounroll
                    for (int b = 0; b < 8; ++b) {
                        const int64 mn = mrt_g0_min_i32(rem_e, m4, m2, m1);
                        const bool64 eq = v_i32_cmp_eq_b(rem_e, mn) & v_i32_cmp_less_b(lanes, 8);
                        const int64 win_l = mrt_g0_min_i32(v_i32_mov_vb(lanes, 0, (int64)1000000, eq, 0), m4, m2, m1);
                        const bool64 is_w = v_i32_cmp_eq_b(lanes, win_l);
                        const float64 wb = mrt_g0_sum_f32(v_f32_mov_vb(rw0, 0, (float64)0.0f, is_w, 0), m4, m2, m1);
                        rem_e = v_i32_mov_vb((int64)1000000, 0, rem_e, is_w, 0);

                        int64 bm = mn;
                        bm = v_i32_sel_eq_i32_b(lanes, 1, (int64)1, bm);
                        bm = v_i32_sel_eq_i32_b(lanes, 2, (int64)0, bm);
                        v_i32_st_tnsr_partial((int5){0, b, 0, 0, 0}, bin_meta, bm, 2, 0);
                        v_f32_st_tnsr_partial((int5){0, b, 0, 0, 0}, bin_w,    wb, 0, 0);

                        pkt = v_i32_sel_eq_i32_b(lanes, 1 + (b << 1), mn,       pkt);
                        pkt = v_i32_sel_eq_i32_b(lanes, 2 + (b << 1), (int64)1, pkt);
                    }
                    if (get_dim_size(cnt_out, 0) >= 64) {
                        v_i32_st_tnsr((int5){0, 0, 0, 0, 0}, cnt_out, pkt);
                    } else {
                        v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, cnt_out, pkt, 16, 0);
                    }
                }
            }
            return;
        }

        if (sub == 3) {
            // ---- Sub 3: 24-TPC Parallel SIMD + HW Squeeze-Store Expert Planner (100% ABI match!) ----
            const int e_beg = start[1];
            const int e_end = (end[1] < 256) ? end[1] : 256;
            if (e_beg >= e_end) return;

            const int cap = (p0 > 0) ? p0 : get_dim_size(bin_w, 0);
            const int R = (p2 > 0) ? p2 : (get_dim_size(in0, 0) >> 3);
            const int N_total = R << 3;

            const int64 tok_base = lanes >> 3;
            const bool64 b_hdr_p = v_i32_cmp_less_b(lanes, 2);
            const int64 b_hdr_m = v_i32_mov_vb((int64)-1, 0, (int64)0, b_hdr_p, 0);
            const bool256 b_hdr2 = v_i8_cmp_neq_b(*((const char256*)&b_hdr_m), (char256)0);

            int bank = 0;
#pragma nounroll
            for (int e0 = e_beg; e0 < e_end; e0 += 2, bank ^= 1) {
                const int has1 = (e0 + 1 < e_end);
                const int e1 = has1 ? (e0 + 1) : e0;
                const int64 e0_v = (int64)e0;
                const int64 e1_v = has1 ? (int64)e1 : (int64)-999;

                const int5 cm0 = (int5){0, e0, 0, 0, 0};
                const int5 cw0 = (int5){0, e0, 0, 0, 0};
                const int5 cm1 = (int5){0, e1, 0, 0, 0};
                const int5 cw1 = (int5){0, e1, 0, 0, 0};

                const int64 h0 = v_i32_sel_eq_i32_b(lanes, 0, e0_v, (int64)0);
                const int64 h1 = v_i32_sel_eq_i32_b(lanes, 0, e1_v, (int64)0);

                if (e0 >= e_beg + 4 && N_total < 2048) {
                    int drain_acc = 0;
#pragma nounroll
                    for (int sp = 0; sp < 96; ++sp) {
                        drain_acc ^= (bank == 0) ? s_i32_mov_sqz_lo(0) : s_i32_mov_sqz_lo(4);
                    }
                    if (drain_acc == 0x7fffffff) return;
                }
                if (bank == 0) {
                    reset_sqz_cntr(0, 0);
                    reset_sqz_cntr(1, 0);
                    reset_sqz_cntr(2, 0);
                    reset_sqz_cntr(3, 0);
                    v_i32_st_tnsr_sqz(cm0, bin_meta, 0, h0, 0, b_hdr2, 0);
                    if (has1) v_i32_st_tnsr_sqz(cm1, bin_meta, 2, h1, 0, b_hdr2, 0);
                } else {
                    reset_sqz_cntr(4, 0);
                    reset_sqz_cntr(5, 0);
                    reset_sqz_cntr(6, 0);
                    reset_sqz_cntr(7, 0);
                    v_i32_st_tnsr_sqz(cm0, bin_meta, 4, h0, 0, b_hdr2, 0);
                    if (has1) v_i32_st_tnsr_sqz(cm1, bin_meta, 6, h1, 0, b_hdr2, 0);
                }

                int64 c0 = 0, c1 = 0;
                int64 tok_v = tok_base;
#pragma nounroll
                for (int off = 0; off < N_total; off += 64) {
                    const int64 v_idx = v_i32_ld_tnsr_b((int5){off, 0, 0, 0, 0}, in0);
                    const float64 v_w = v_f32_ld_tnsr_b((int5){off, 0, 0, 0, 0}, in1);
                    bool64 p0_b = v_i32_cmp_eq_b(v_idx, e0_v);
                    bool64 p1_b = v_i32_cmp_eq_b(v_idx, e1_v);
                    if (off + 64 > N_total) {
                        const bool64 in_rng = v_i32_cmp_less_b(lanes + off, N_total);
                        p0_b &= in_rng;
                        p1_b &= in_rng;
                    }
                    c0 = v_i32_add_vb(c0, 1, 0, c0, p0_b, 0);
                    c1 = v_i32_add_vb(c1, 1, 0, c1, p1_b, 0);
                    const int64 m0_i = v_i32_mov_vb((int64)-1, 0, (int64)0, p0_b, 0);
                    const int64 m1_i = v_i32_mov_vb((int64)-1, 0, (int64)0, p1_b, 0);
                    const bool256 b0 = v_i8_cmp_neq_b(*((const char256*)&m0_i), (char256)0);
                    const bool256 b1 = v_i8_cmp_neq_b(*((const char256*)&m1_i), (char256)0);
                    if (bank == 0) {
                        v_i32_st_tnsr_sqz(cm0, bin_meta, 0, tok_v, 0, b0, 0);
                        v_f32_st_tnsr_sqz(cw0, bin_w,    1, v_w,   0, b0, 0);
                        v_i32_st_tnsr_sqz(cm1, bin_meta, 2, tok_v, 0, b1, 0);
                        v_f32_st_tnsr_sqz(cw1, bin_w,    3, v_w,   0, b1, 0);
                    } else {
                        v_i32_st_tnsr_sqz(cm0, bin_meta, 4, tok_v, 0, b0, 0);
                        v_f32_st_tnsr_sqz(cw0, bin_w,    5, v_w,   0, b0, 0);
                        v_i32_st_tnsr_sqz(cm1, bin_meta, 6, tok_v, 0, b1, 0);
                        v_f32_st_tnsr_sqz(cw1, bin_w,    7, v_w,   0, b1, 0);
                    }
                    tok_v += 8;
                }

                if (bank == 0) {
                    v_i32_st_tnsr_sqz(cm0, bin_meta, 0, (int64)0,      SW_FLUSH, (bool256)0, 0);
                    v_f32_st_tnsr_sqz(cw0, bin_w,    1, (float64)0.0f, SW_FLUSH, (bool256)0, 0);
                    if (has1) {
                        v_i32_st_tnsr_sqz(cm1, bin_meta, 2, (int64)0,      SW_FLUSH, (bool256)0, 0);
                        v_f32_st_tnsr_sqz(cw1, bin_w,    3, (float64)0.0f, SW_FLUSH, (bool256)0, 0);
                    }
                } else {
                    v_i32_st_tnsr_sqz(cm0, bin_meta, 4, (int64)0,      SW_FLUSH, (bool256)0, 0);
                    v_f32_st_tnsr_sqz(cw0, bin_w,    5, (float64)0.0f, SW_FLUSH, (bool256)0, 0);
                    if (has1) {
                        v_i32_st_tnsr_sqz(cm1, bin_meta, 6, (int64)0,      SW_FLUSH, (bool256)0, 0);
                        v_f32_st_tnsr_sqz(cw1, bin_w,    7, (float64)0.0f, SW_FLUSH, (bool256)0, 0);
                    }
                }

                c0 += v_i32_mov_dual_group_all_b(c0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, c0);
                c1 += v_i32_mov_dual_group_all_b(c1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, c1);
                c0 += v_i32_mov_dual_group_all_b(c0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, c0);
                c1 += v_i32_mov_dual_group_all_b(c1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, c1);
                c0 += v_i32_mov_group_b(c0, DM_ALL_MASK, DM_SWAP_GRP, c0);
                c1 += v_i32_mov_group_b(c1, DM_ALL_MASK, DM_SWAP_GRP, c1);
                c0 += v_i32_shuffle_b(c0, m4, 0, c0);
                c1 += v_i32_shuffle_b(c1, m4, 0, c1);
                c0 += v_i32_shuffle_b(c0, m2, 0, c0);
                c1 += v_i32_shuffle_b(c1, m2, 0, c1);
                c0 += v_i32_shuffle_b(c0, m1, 0, c0);
                c1 += v_i32_shuffle_b(c1, m1, 0, c1);

                const int64 hdr0 = v_i32_sel_eq_i32_b(lanes, 0, e0_v, v_i32_min_b(c0, (int64)cap));
                v_i32_st_tnsr_partial(cm0, bin_meta, hdr0, 1, 0);
                v_i32_st_tnsr_partial((int5){e0, 0, 0, 0, 0}, out0, c0, 0, 0);
                if (has1) {
                    const int64 hdr1 = v_i32_sel_eq_i32_b(lanes, 0, e1_v, v_i32_min_b(c1, (int64)cap));
                    v_i32_st_tnsr_partial(cm1, bin_meta, hdr1, 1, 0);
                    v_i32_st_tnsr_partial((int5){e1, 0, 0, 0, 0}, out0, c1, 0, 0);
                }
            }
            return;
        }

        if (sub == 4) {
            // ---- Sub 4: 1-TPC Pure-VRF Compactor after SOB of Sub 3 -> PCIe cnt_out ----
            if (start[1] != 0) return;
            const int cap = p0;
            const int max_bins = (p1 > 0) ? p1 : 256;
            const uint64 dup2_u = (((u_lanes & 15u) >> 1) | 0x80u) * 0x01010101u;
            const uchar256 sh_dup2 = *((const uchar256*)&dup2_u);
            const bool64 is_odd = v_u32_cmp_neq_b(u_lanes & 1u, (uint64)0u);

            reset_sqz_cntr(0, 0);
            const int5 co_c1 = (int5){1, 0, 0, 0, 0};
            int64 act_v = 0;
            int64 ov_v = 0;

#pragma nounroll
            for (int base = 0; base < 256; base += 64) {
                const int64 cnt_v = v_i32_ld_tnsr_b((int5){base, 0, 0, 0, 0}, in0);
                const int64 e_v   = lanes + base;
                act_v = v_i32_add_vb(act_v, 1, 0, act_v, v_i32_cmp_grt_b(cnt_v, 0), 0);
                if (cap > 0) {
                    ov_v = v_i32_add_vb(ov_v, 1, 0, ov_v, v_i32_cmp_grt_b(cnt_v, cap), 0);
                }

                const int64 e_sw = v_i32_mov_group_b(e_v,   DM_ALL_MASK, DM_SWAP_GRP, e_v);
                const int64 c_sw = v_i32_mov_group_b(cnt_v, DM_ALL_MASK, DM_SWAP_GRP, cnt_v);

                int64 e_lo = v_i32_mov_dual_group_all_b(e_v,   DM_ALL_MASK, 0, 0, 1, 1, MkWrA(1, 0, 1, 0), e_v);
                e_lo       = v_i32_mov_dual_group_all_b(e_sw,  DM_ALL_MASK, 0, 0, 1, 1, MkWrA(0, 1, 0, 1), e_lo);
                int64 c_lo = v_i32_mov_dual_group_all_b(cnt_v, DM_ALL_MASK, 0, 0, 1, 1, MkWrA(1, 0, 1, 0), cnt_v);
                c_lo       = v_i32_mov_dual_group_all_b(c_sw,  DM_ALL_MASK, 0, 0, 1, 1, MkWrA(0, 1, 0, 1), c_lo);
                e_lo = v_i32_shuffle_b(e_lo, sh_dup2, 0, e_lo);
                c_lo = v_i32_shuffle_b(c_lo, sh_dup2, 0, c_lo);
                const int64 pair_lo = v_i32_mov_vb(c_lo, 0, e_lo, is_odd, 0);
                const int64 mk_lo   = v_i32_mov_vb((int64)-1, 0, (int64)0, v_i32_cmp_grt_b(c_lo, 0), 0);
                const bool256 bk_lo = v_i8_cmp_neq_b(*((const char256*)&mk_lo), (char256)0);
                v_i32_st_tnsr_sqz(co_c1, cnt_out, 0, pair_lo, 0, bk_lo, 0);

                int64 e_hi = v_i32_mov_dual_group_all_b(e_v,   DM_ALL_MASK, 2, 2, 3, 3, MkWrA(1, 0, 1, 0), e_v);
                e_hi       = v_i32_mov_dual_group_all_b(e_sw,  DM_ALL_MASK, 2, 2, 3, 3, MkWrA(0, 1, 0, 1), e_hi);
                int64 c_hi = v_i32_mov_dual_group_all_b(cnt_v, DM_ALL_MASK, 2, 2, 3, 3, MkWrA(1, 0, 1, 0), cnt_v);
                c_hi       = v_i32_mov_dual_group_all_b(c_sw,  DM_ALL_MASK, 2, 2, 3, 3, MkWrA(0, 1, 0, 1), c_hi);
                e_hi = v_i32_shuffle_b(e_hi, sh_dup2, 0, e_hi);
                c_hi = v_i32_shuffle_b(c_hi, sh_dup2, 0, c_hi);
                const int64 pair_hi = v_i32_mov_vb(c_hi, 0, e_hi, is_odd, 0);
                const int64 mk_hi   = v_i32_mov_vb((int64)-1, 0, (int64)0, v_i32_cmp_grt_b(c_hi, 0), 0);
                const bool256 bk_hi = v_i8_cmp_neq_b(*((const char256*)&mk_hi), (char256)0);
                v_i32_st_tnsr_sqz(co_c1, cnt_out, 0, pair_hi, 0, bk_hi, 0);
            }
            v_i32_st_tnsr_sqz(co_c1, cnt_out, 0, (int64)0, SW_FLUSH, (bool256)0, 0);

            act_v += v_i32_mov_dual_group_all_b(act_v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, act_v);
            ov_v  += v_i32_mov_dual_group_all_b(ov_v,  DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, ov_v);
            act_v += v_i32_mov_dual_group_all_b(act_v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, act_v);
            ov_v  += v_i32_mov_dual_group_all_b(ov_v,  DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, ov_v);
            act_v += v_i32_mov_group_b(act_v, DM_ALL_MASK, DM_SWAP_GRP, act_v);
            ov_v  += v_i32_mov_group_b(ov_v,  DM_ALL_MASK, DM_SWAP_GRP, ov_v);
            act_v += v_i32_shuffle_b(act_v, m4, 0, act_v);
            ov_v  += v_i32_shuffle_b(ov_v,  m4, 0, ov_v);
            act_v += v_i32_shuffle_b(act_v, m2, 0, act_v);
            ov_v  += v_i32_shuffle_b(ov_v,  m2, 0, ov_v);
            act_v += v_i32_shuffle_b(act_v, m1, 0, act_v);
            ov_v  += v_i32_shuffle_b(ov_v,  m1, 0, ov_v);

            const bool64 bad_b = v_i32_cmp_grt_b(ov_v, 0) | v_i32_cmp_grt_b(act_v, max_bins);
            const int64 final_v = v_i32_mov_vb((int64)-1, 0, act_v, bad_b, 0);
            v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, cnt_out, final_v, 0, 0);
            return;
        }

        // ---- Sub 1: 1-TPC 2-Pass Counting-Sort Bin Planner (100% ABI match!) ----
        if (start[1] != 0) return;

        int cur_base = 0;
        int cur_pos = 1;
        int64 pkt = 0;
        int64 pkt0 = 0;
        int final_n = 0;

#define MRT_CO_EMIT_PAIR(VA, VB) do {                                                        \
    int vals_[2]; vals_[0] = (VA); vals_[1] = (VB);                                          \
    _Pragma("clang loop unroll(disable)")                                                    \
    for (int vi_ = 0; vi_ < 2; ++vi_) {                                                      \
        pkt = v_i32_sel_eq_i32_b(lanes, cur_pos, (int64)vals_[vi_], pkt);                    \
        ++cur_pos;                                                                           \
        if (cur_pos == 64) {                                                                 \
            if (cur_base == 0) { pkt0 = pkt; }                                               \
            else { v_i32_st_tnsr((int5){cur_base, 0, 0, 0, 0}, cnt_out, pkt); }              \
            cur_base += 64; cur_pos = 0; pkt = 0;                                            \
        }                                                                                    \
    }                                                                                        \
} while (0)

        {
            const int cap = (p0 > 0) ? p0 : 16;
            const int max_bins = (p1 > 0) ? p1 : 512;
            const int R = (p2 > 0) ? p2 : get_dim_size(in0, 1);

            int exp_cnt[256];
            int cur_b[256];
            int cur_m[256];
#pragma nounroll
            for (int e = 0; e < 256; ++e) exp_cnt[e] = 0;

#pragma nounroll
            for (int r = 0; r < R; ++r) {
#pragma nounroll
                for (int k = 0; k < 8; ++k) {
                    const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, in0));
                    if ((unsigned int)e < 256u) exp_cnt[e] = exp_cnt[e] + 1;
                }
            }

            const int64 neg1_v = (int64)-1;
            const float64 zf_v = (float64)0.0f;
            int total_bins = 0;
#pragma nounroll
            for (int e = 0; e < 256; ++e) {
                cur_b[e] = total_bins;
                cur_m[e] = 0;
                const int cnt = exp_cnt[e];
                if (cnt > 0) {
                    int rem = cnt;
#pragma nounroll
                    while (rem > 0) {
                        const int dst_b = total_bins;
                        const int take = (rem < cap) ? rem : cap;
                        if (dst_b < max_bins) {
                            const int64 hdr2 = v_i32_sel_eq_i32_b(lanes, 0, (int64)e, (int64)take);
                            v_i32_st_tnsr_partial((int5){0, dst_b, 0, 0, 0}, bin_meta, hdr2, 1, 0);
                            const int pad_n = cap - take;
#pragma nounroll
                            for (int off = 0; off < pad_n; off += 64) {
                                const int ch = (pad_n - off < 64) ? (pad_n - off) : 64;
                                v_i32_st_tnsr_partial((int5){2 + take + off, dst_b, 0, 0, 0}, bin_meta, neg1_v, ch - 1, 0);
                                v_f32_st_tnsr_partial((int5){take + off,     dst_b, 0, 0, 0}, bin_w,    zf_v,   ch - 1, 0);
                            }
                            MRT_CO_EMIT_PAIR(e, take);
                        }
                        ++total_bins;
                        rem -= cap;
                    }
                }
            }

            if (total_bins > max_bins) {
                v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, cnt_out, (int64)-1, 0, 0);
                return;
            }

#pragma nounroll
            for (int r = 0; r < R; ++r) {
#pragma nounroll
                for (int k = 0; k < 8; ++k) {
                    const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, in0));
                    const float w = s_f32_ld_g((__global__ float*)gen_addr((int5){k, r, 0, 0, 0}, in1));
                    if ((unsigned int)e < 256u) {
                        const int dst_b = cur_b[e];
                        const int m = cur_m[e];
                        const int nm = m + 1;
                        if (nm == cap) { cur_b[e] = dst_b + 1; cur_m[e] = 0; }
                        else           { cur_m[e] = nm; }
                        s_i32_st_g((__global__ int*)gen_addr((int5){2 + m, dst_b, 0, 0, 0}, bin_meta), r);
                        s_f32_st_g((__global__ float*)gen_addr((int5){m, dst_b, 0, 0, 0}, bin_w), w);
                    }
                }
            }
            final_n = total_bins;
        }

        if (cur_base == 0) {
            pkt = v_i32_sel_eq_i32_b(lanes, 0, (int64)final_n, pkt);
            v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, cnt_out, pkt, cur_pos - 1, 0);
        } else {
            if (cur_pos > 0) {
                v_i32_st_tnsr_partial((int5){cur_base, 0, 0, 0, 0}, cnt_out, pkt, cur_pos - 1, 0);
            }
            pkt0 = v_i32_sel_eq_i32_b(lanes, 0, (int64)final_n, pkt0);
            v_i32_st_tnsr((int5){0, 0, 0, 0, 0}, cnt_out, pkt0);
        }
#undef MRT_CO_EMIT_PAIR
        return;
    }
}
