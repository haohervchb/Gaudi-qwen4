// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B (BF16) Pure-BF16 MoE Ops: Router (FP32 Softmax -> Top-8 -> Renorm + Bin Planner),
//   Gather, SwiGLU (Routed & Shared), Weighted FP32 Scatter-Add, and Shared-Expert Gate Finalize
//   (100% LUT-free, small_vlm = 0, ZERO STU->SLD hazards!).
//
// Modes (`flags & 7`):
//   - Mode 0 (moe_route_softmax_top8_plan):
//       256 experts -> EXACT FP32 softmax BEFORE top-8 -> top-8 (eid, w) -> renormalize w /= sum(w),
//       plus active-expert bin planner & PCIe cnt_out ([n_active, eid_0, cnt_0, ...], zero download_sync!).
//       Hardware-coherent sub-modes `sub = ((flags >> 3) & 3) | (((flags >> 6) & 1) << 2)`:
//         sub == 0 (route_24tpc): 24-TPC parallel softmax + top-8 + renorm -> topk_idx [8,R], topk_w [8,R].
//                                 Grid: dim 1 = r in [0 .. R).
//         sub == 1 (plan_1tpc):   1-TPC fast 2-pass counting sort (after SOB barrier!) -> bin_meta, bin_w, PCIe cnt_out.
//                                 Best for small decode R <= 16 (zero udiv, vectorized padding & PCIe burst). Grid: [0..1).
//         sub == 2 (r1_fused):    1-TPC pure-VRF single-dispatch route + ascending top-8 bin plan + PCIe cnt_out
//                                 for R = 1 decode (ZERO SOB, ZERO V->S, ZERO STU->SLD!). Grid: dim 1 = [0..1).
//         sub == 3 (plan_24tpc):  24-TPC parallel SIMD + HW squeeze-store expert planner for prefill & batch R = 8..4096!
//                                 Each TPC owns ~10-11 contiguous experts e in [0..256), scans flat 1D topk_idx [8*R] I32
//                                 and topk_w [8*R] F32, writes bin_meta [2+cap, 256] (bin_id == eid!), bin_w [cap, 256],
//                                 and out0 = expert_cnt [256] I32. Grid: dim 1 = e in [0 .. 256) (24 TPCs).
//         sub == 4 (plan_pcie):   1-TPC compactor after SOB of sub == 3: reads in0 = expert_cnt [256] I32, emits
//                                 256B-aligned PCIe cnt_out [1 + 2*256] I32 ([0]=n_active or -1 if any cnt > cap,
//                                 [1+2b]=eid_b, [2+2b]=cnt_b; chunk 0 written LAST!). Grid: dim 1 = [0..1).
//   - Mode 1 (moe_gather_bf16):
//       Gathers x_in [2048, R] BF16 into x_tile [2048, cap] BF16 for active bin p0 (zeros padded rows >= cnt).
//       Grid: dim 1 = m in [0 .. cap).
//   - Mode 2 (moe_swiglu_bf16):
//       h[i, m] = silu(gu[i, m]) * gu[I + i, m] ([2*I, M] -> [I, M] BF16; I = 512 for routed & shared experts!).
//       Grid: dim 1 = m in [0 .. M).
//   - Mode 3 (moe_scatter_add_f32):
//       Weighted FP32 scatter-add acc[:, tok_id] += weight * dn_tile[:, m] ([2048, cap] BF16 -> [2048, R] F32)
//       for active bin p0 (race-free across 24 TPCs; optional direct_r1 mode for R = 1 zero-gather!).
//       Grid: dim 1 = m in [0 .. cap) (or ct in [0 .. 16) when direct_r1 == 1).
//   - Mode 4 (moe_finalize_shared):
//       Computes s_gate = sigmoid(dot(x_in[:, r], shared_gate_w[:])),
//       writes out_bf16[:, r] = to_bf16(acc[:, r] + s_gate * shared_dn[:, r]) AND zeroes acc[:, r] in-place!
//       Grid: dim 1 = r in [0 .. R).
//   - Mode 5 (moe_gather_batched, ELF qwen4_moe_batched.o):
//       1-dispatch batched gather across K bins x cap slots -> x_tiles [2048, K*cap] BF16 (24 TPCs)!
//       Supports contiguous bins [b0..b0+K-1] (bit 3=0) OR arbitrary bin_ids[K] I32 (bit 3=1).
//       Optional write_tok_slots (bit 5=1): simultaneously populates tok_slots[8, R] I32 on-device
//       (using in2=topk_idx[8,R] I32, out1=tok_slots[8,R] I32 via race-free STU partial store!) with ZERO CPU download!
//       Grid: dim 1 = idx in [0 .. K*cap) across 24 TPCs.
//   - Mode 6 (moe_scatter_batched, ELF qwen4_moe_batched.o):
//       1-dispatch zero-atomic token-parallel batched scatter-add across K*cap down-proj rows!
//       Reads dn_tiles [2048, K*cap] BF16, tok_slots [8, R] I32 (-1 = not in wave), topk_w [8, R] F32.
//       Supports channel split p1 in {1,2,4,8} (grid = R * split_c -> saturates all 24 TPCs even for R=2..12!),
//       is_first_wave (bit 5=1: skips acc load!), do_finalize_shared (bit 3=1: fuses shared_gate*shared_dn -> out_bf16!),
//       reset_tok_slots (bit 6=1: resets tok_slots[:, r] = -1 when split_c==1!), zero_acc_on_fin (bit 7=1).
//       Grid: dim 1 = item in [0 .. R * split_c) across 24 TPCs.
//   - Mode 7 (moe_r1_sum8_finalize, ELF qwen4_moe_batched.o):
//       1-dispatch R=1 fused sum_{k=0..7}(topk_w[k] * dn_8[:, k]) + sigmoid(dot(x_in, shared_gate_w)) * shared_dn -> out_bf16!
//       Eliminates 8 serial scatter_add + finalize_shared + all acc HBM traffic in ~12 us across 16 TPCs!
//       Grid: dim 1 = ct in [0 .. 16) (128 channels/TPC).
//
// Tensors (8 <= 16 TPC limit, dim 0 fastest):
//   0 in0      M0(sub 0/2): logits [256,R] F32/BF16 | M0(sub 1): topk_idx [8,R] I32 | M0(sub 3): topk_idx [8*R] I32
//              M0(sub 4): expert_cnt [256] I32 | M1/5: x_in [2048,R] BF16 | M2: gu [2*I,M] BF16
//              M3: dn_tile [2048,cap] BF16 | M4: x_in [2048,R] BF16 | M6: dn_tiles [2048,K*cap] BF16 | M7: dn_8 [2048,8] BF16
//   1 in1      M0(sub 1/3): topk_w | M3(direct_r1): topk_w [8,1] F32 | M4: shared_gate_w [2048] BF16/F32
//              M5: bin_ids [K] I32 (if bit 3=1) | M6: x_in [2048,R] BF16 (if bit 3=1) | M7: topk_w [8,1] F32
//   2 in2      M4: shared_dn [2048,R] BF16 | M5: topk_idx [8,R] I32 (if bit 5=1)
//              M6: shared_gate_w [2048] BF16/F32 (if bit 3=1) | M7: x_in [2048,1] BF16
//   3 bin_meta M0/1/2/3/5: bin_meta [2 + cap, max_bins] I32 | M6: tok_slots [8,R] I32 | M7: shared_gate_w [2048] BF16/F32
//   4 bin_w    M0/3: bin_w [cap, max_bins] F32 | M6: topk_w [8,R] F32 | M7: shared_dn [2048,1] BF16
//   5 out0     M0(sub 0/2): topk_idx | M0(sub 3): expert_cnt [256] I32 | M1: x_tile [2048,cap] BF16 | M2: h_out [I,M] BF16
//              M3: acc [2048,R] F32 | M4/6/7: out_bf16 [2048,R] BF16 | M5: x_tiles [2048,K*cap] BF16
//   6 out1     M0(sub 0/2): topk_w | M4/6: acc [2048,R] F32 | M5: tok_slots [8,R] I32 (if bit 5=1) | else dummy
//   7 cnt_out  M0(sub 1/2/4): cnt_out [1 + 2*max_bins] I32 (PCIe) | M6: shared_dn [2048,R] BF16 (if bit 3=1) | else dummy
//
// Scalar SRFs (4):
//   S0 int p0     (M0 sub 1/3/4: cap; M1/2/3: bin_id; M5: b0 [if bit 3=0]; M6: R [<=0->inferred]; M7: 0)
//   S1 int p1     (M0 sub 1/4: max_bins; M5: K; M6: split_c in {1,2,4,8} [<=1->1]; M7: 0)
//   S2 int p2     (M0 sub 1/3: R; M5: cap; M6/7: 0)
//   S3 int flags  (bits 0..2: mode [0..7];
//                  M0: sub = ((flags>>3)&3) | (((flags>>6)&1)<<2), bit 5 = logits_bf16;
//                  M2: bit 3 = skip_pad; M3: bit 3 = direct_r1; M4: bit 3 = gate_w_is_f32;
//                  M5: bit 3 = use_bin_ids, bit 4 = skip_zero_pad, bit 5 = write_tok_slots;
//                  M6: bit 3 = do_finalize_shared, bit 4 = gate_w_is_f32, bit 5 = is_first_wave,
//                      bit 6 = reset_tok_slots [split_c==1], bit 7 = zero_acc_on_fin;
//                  M7: bit 3 = gate_w_is_f32)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef Q4_MOE_MODE_MASK
#define Q4_MOE_MODE_MASK 0x1f
#endif

#if (Q4_MOE_MODE_MASK & 0x01)
__local__ float64 moe_ev[4];

static inline float64 moe_rmax_m(float64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, m4, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, m2, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, m1, 0, v));
    return v;
}

static inline float64 moe_rsum_m(float64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v);
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v);
    v += v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    v += v_f32_shuffle_b(v, m4, 0, v);
    v += v_f32_shuffle_b(v, m2, 0, v);
    v += v_f32_shuffle_b(v, m1, 0, v);
    return v;
}

static inline int64 moe_rmin_i32_m(int64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v));
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v));
    v = v_i32_min_b(v, v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m4, 0, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m2, 0, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m1, 0, v));
    return v;
}

// Exact DG0 Group-0 minimum broadcast to ALL 16 lanes of DG0 (0..15) so G1 lanes (9,11,13,15)
// match G0 lanes (0..7) even when the max remaining expert sits in lane 7!
static inline int64 moe_g0_min_i32(int64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m4, 0, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m2, 0, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m1, 0, v));
    v = v_i32_min_b(v, v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v));
    return v;
}

static inline float64 moe_g0_sum_f32(float64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v += v_f32_shuffle_b(v, m4, 0, v);
    v += v_f32_shuffle_b(v, m2, 0, v);
    v += v_f32_shuffle_b(v, m1, 0, v);
    return v;
}

// 2-way interleaved LUT-free FP32 exp(x) (exact Cody-Waite degree-6 Taylor, zero spills, compact .text!)
#define MOE_EXP2_F32(X0, X1, O0, O1) do {                                                               \
    const float64 xc0_ = v_f32_min_b((X0), 87.33654475f);                                               \
    const float64 xc1_ = v_f32_min_b((X1), 87.33654475f);                                               \
    const float64 t0_ = v_f32_max_b(xc0_ * 1.44269504088896341f, -127.0f);                              \
    const float64 t1_ = v_f32_max_b(xc1_ * 1.44269504088896341f, -127.0f);                              \
    const float64 ti0_ = v_f32_nearbyint_b(t0_);                                                        \
    const float64 ti1_ = v_f32_nearbyint_b(t1_);                                                        \
    float64 g0_ = v_f32_mac_b(ti0_, -0.693145751953125f, xc0_);                                         \
    float64 g1_ = v_f32_mac_b(ti1_, -0.693145751953125f, xc1_);                                         \
    g0_ = v_f32_mac_b(ti0_, -1.4286068203094172e-6f, g0_);                                              \
    g1_ = v_f32_mac_b(ti1_, -1.4286068203094172e-6f, g1_);                                              \
    float64 p0_ = 1.0f / 720.0f, p1_ = 1.0f / 720.0f;                                                   \
    p0_ = v_f32_mac_b(p0_, g0_, (float64)(1.0f / 120.0f));                                              \
    p1_ = v_f32_mac_b(p1_, g1_, (float64)(1.0f / 120.0f));                                              \
    p0_ = v_f32_mac_b(p0_, g0_, (float64)(1.0f / 24.0f));                                               \
    p1_ = v_f32_mac_b(p1_, g1_, (float64)(1.0f / 24.0f));                                               \
    p0_ = v_f32_mac_b(p0_, g0_, (float64)(1.0f / 6.0f));                                                \
    p1_ = v_f32_mac_b(p1_, g1_, (float64)(1.0f / 6.0f));                                                \
    p0_ = v_f32_mac_b(p0_, g0_, (float64)0.5f); p1_ = v_f32_mac_b(p1_, g1_, (float64)0.5f);             \
    p0_ = v_f32_mac_b(p0_, g0_, (float64)1.0f); p1_ = v_f32_mac_b(p1_, g1_, (float64)1.0f);             \
    p0_ = v_f32_mac_b(p0_, g0_, (float64)1.0f); p1_ = v_f32_mac_b(p1_, g1_, (float64)1.0f);             \
    const int64 e0_ = v_convert_f32_to_i32_b(ti0_, SW_RHNE) << 23;                                      \
    const int64 e1_ = v_convert_f32_to_i32_b(ti1_, SW_RHNE) << 23;                                      \
    (O0) = v_f32_sel_less_f32_b(t0_, -126.0f, 0.0f, as_float64(as_int64(p0_) + e0_));                   \
    (O1) = v_f32_sel_less_f32_b(t1_, -126.0f, 0.0f, as_float64(as_int64(p1_) + e1_));                   \
} while (0)

typedef struct {
    int64   idx;
    float64 w;
} moe_top8_t;

// Exact FP32 Softmax over 256 experts -> top-8 (eid, w) -> renorm w /= sum(w) purely in VRF!
static inline moe_top8_t moe_softmax_top8_row(
    tensor logits, int r, int logits_bf16, int nq_runtime,
    int64 lanes, uchar256 m4, uchar256 m2, uchar256 m1)
{
    float64 l0, l1, l2, l3;
    if (logits_bf16) {
        const float128 p0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, logits), SW_LINEAR);
        const float128 p1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, logits), SW_LINEAR);
        l0 = p0.v1; l1 = p0.v2; l2 = p1.v1; l3 = p1.v2;
    } else {
        l0 = v_f32_ld_tnsr_b((int5){0,   r, 0, 0, 0}, logits);
        l1 = v_f32_ld_tnsr_b((int5){64,  r, 0, 0, 0}, logits);
        l2 = v_f32_ld_tnsr_b((int5){128, r, 0, 0, 0}, logits);
        l3 = v_f32_ld_tnsr_b((int5){192, r, 0, 0, 0}, logits);
    }

    // 1. Exact FP32 Softmax BEFORE Top-8 (2-way interleaved loop, runtime bound prevents unroll/peel!)
    const float64 mx = moe_rmax_m(v_f32_max_b(v_f32_max_b(l0, l1), v_f32_max_b(l2, l3)), m4, m2, m1);
    moe_ev[0] = l0 - mx; moe_ev[1] = l1 - mx; moe_ev[2] = l2 - mx; moe_ev[3] = l3 - mx;
#pragma nounroll
    for (int q = 0; q < nq_runtime; q += 2) {
        float64 oa, ob;
        MOE_EXP2_F32(moe_ev[q], moe_ev[q + 1], oa, ob);
        moe_ev[q] = oa;
        moe_ev[q + 1] = ob;
    }
    const float64 e0 = moe_ev[0], e1 = moe_ev[1], e2 = moe_ev[2], e3 = moe_ev[3];
    const float64 inv_s = dm_rcp(moe_rsum_m((e0 + e1) + (e2 + e3), m4, m2, m1));
    float64 p0 = e0 * inv_s;
    float64 p1 = e1 * inv_s;
    float64 p2 = e2 * inv_s;
    float64 p3 = e3 * inv_s;

    // 2. Pure-VRF deterministic Top-8 selection (ties break toward lowest expert id!)
    const float64 ninf = as_float64((int64)0xff800000);
    const int64 idx1 = lanes + 64, idx2 = lanes + 128, idx3 = lanes + 192;
    int64 sel_idx = 0;
    float64 sel_w = 0.0f;
    float64 sum_w = 0.0f;

#pragma nounroll
    for (int k = 0; k < 8; ++k) {
        const bool64 g1 = v_f32_cmp_grt_b(p1, p0);
        const float64 m01 = v_f32_mov_vb(p1, 0, p0, g1, 0);
        const int64   e01 = v_i32_mov_vb(idx1, 0, lanes, g1, 0);

        const bool64 g3 = v_f32_cmp_grt_b(p3, p2);
        const float64 m23 = v_f32_mov_vb(p3, 0, p2, g3, 0);
        const int64   e23 = v_i32_mov_vb(idx3, 0, idx2, g3, 0);

        const bool64 g23 = v_f32_cmp_grt_b(m23, m01);
        const float64 cmx = v_f32_mov_vb(m23, 0, m01, g23, 0);
        const int64   ce  = v_i32_mov_vb(e23, 0, e01, g23, 0);

        const float64 topv = moe_rmax_m(cmx, m4, m2, m1);
        const bool64 eq = v_f32_cmp_eq_b(cmx, topv);
        const int64 best_e = moe_rmin_i32_m(v_i32_mov_vb(ce, 0, (int64)1000000, eq, 0), m4, m2, m1);

        if (k < 7) {
            p0 = v_f32_mov_vb(ninf, 0, p0, v_i32_cmp_eq_b(lanes, best_e), 0);
            p1 = v_f32_mov_vb(ninf, 0, p1, v_i32_cmp_eq_b(idx1,  best_e), 0);
            p2 = v_f32_mov_vb(ninf, 0, p2, v_i32_cmp_eq_b(idx2,  best_e), 0);
            p3 = v_f32_mov_vb(ninf, 0, p3, v_i32_cmp_eq_b(idx3,  best_e), 0);
        }
        const bool64 is_k = v_i32_cmp_eq_b(lanes, k);
        sel_idx = v_i32_mov_vb(best_e, 0, sel_idx, is_k, 0);
        sel_w   = v_f32_mov_vb(topv,   0, sel_w,   is_k, 0);
        sum_w  += topv;
    }

    // 3. Renormalize top-8 weights: w /= sum(w)
    const float64 inv_tw = dm_rcp(sum_w + 1.0e-20f);
    moe_top8_t res;
    res.idx = sel_idx;
    res.w   = sel_w * inv_tw;
    return res;
}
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

#if (Q4_MOE_MODE_MASK & 0x01)
    if (mode == 0) {
        // ---- Mode 0: moe_route_softmax_top8_plan ----
        const int sub = ((flags >> 3) & 3) | (((flags >> 6) & 1) << 2);
        const int logits_bf16 = (flags >> 5) & 1;

        const uint64 u_lanes = read_lane_id_4b_b();
        const int64 lanes = as_int64(u_lanes);
        const uint64 l8 = u_lanes & 7u;
        const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 m4 = *((const uchar256*)&c4_u);
        const uchar256 m2 = *((const uchar256*)&c2_u);
        const uchar256 m1 = *((const uchar256*)&c1_u);

        if (sub == 0 || sub == 2) {
            // Single call site for moe_softmax_top8_row shared by sub==0 (24-TPC) & sub==2 (1-TPC R=1 fused!)
            const int nq_rt = (p0 == -999999) ? p1 : 4;
            const int r_end = (sub == 2) ? ((start[1] == 0) ? 1 : 0) : end[1];
            const int r_beg = (sub == 2) ? 0 : start[1];
            for (int r = r_beg; r < r_end; ++r) {
                const moe_top8_t t8 = moe_softmax_top8_row(in0, r, logits_bf16, nq_rt, lanes, m4, m2, m1);
                v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out0, t8.idx, 7, 0);
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out1, t8.w,   7, 0);

                if (sub == 2) {
                    // Pure-VRF ascending top-8 bin plan + single-burst PCIe cnt_out for R=1 decode (ZERO STU->SLD!)
                    int64 rem_e = v_i32_sel_less_i32_b(lanes, 8, t8.idx, (int64)1000000);
                    int64 pkt = v_i32_sel_eq_i32_b(lanes, 0, (int64)8, (int64)0);

#pragma nounroll
                    for (int b = 0; b < 8; ++b) {
                        const int64 mn = moe_g0_min_i32(rem_e, m4, m2, m1);
                        const bool64 eq = v_i32_cmp_eq_b(rem_e, mn) & v_i32_cmp_less_b(lanes, 8);
                        const int64 win_l = moe_g0_min_i32(v_i32_mov_vb(lanes, 0, (int64)1000000, eq, 0), m4, m2, m1);
                        const bool64 is_w = v_i32_cmp_eq_b(lanes, win_l);
                        const float64 wb = moe_g0_sum_f32(v_f32_mov_vb(t8.w, 0, (float64)0.0f, is_w, 0), m4, m2, m1);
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
            // ---- Sub 3: 24-TPC Parallel SIMD + HW Squeeze-Store Expert Planner (bin_id == eid!) ----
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

                // Alternate counter banks (0..3 vs 4..7); before reusing a bank on short loops (R < 256),
                // drain prior bank's STU SW_FLUSH via bounded hw_reg reads so SPU reset NEVER overtakes STU!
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

                // 2-way interleaved 64-lane horizontal sum for c0, c1 (broadcast to all 64 lanes, ZERO V->S!)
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

                // Same STU pipeline strictly ordered after SW_FLUSH: write [e, min(cnt, cap)] and true expert_cnt[e]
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
            // ---- Sub 4: 1-TPC Pure-VRF Compactor after SOB of Sub 3 -> PCIe cnt_out (ZERO s_i32_ld_g!) ----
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

                // Low 32 experts (base + 0..31) -> interleaved [e0, cnt0, ..., e31, cnt31]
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

                // High 32 experts (base + 32..63) -> interleaved [e32, cnt32, ..., e63, cnt63]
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

        // ---- Sub 1: Fast 1-TPC 2-Pass Counting-Sort Bin Planner (zero udiv, vectorized pad & PCIe burst!) ----
        if (start[1] != 0) return;

        int cur_base = 0;
        int cur_pos = 1;
        int64 pkt = 0;
        int64 pkt0 = 0;
        int final_n = 0;

#define Q4_CO_EMIT_PAIR(VA, VB) do {                                                        \
    int vals_[2]; vals_[0] = (VA); vals_[1] = (VB);                                         \
    _Pragma("clang loop unroll(disable)")                                                   \
    for (int vi_ = 0; vi_ < 2; ++vi_) {                                                     \
        pkt = v_i32_sel_eq_i32_b(lanes, cur_pos, (int64)vals_[vi_], pkt);                   \
        ++cur_pos;                                                                          \
        if (cur_pos == 64) {                                                                \
            if (cur_base == 0) { pkt0 = pkt; }                                              \
            else { v_i32_st_tnsr((int5){cur_base, 0, 0, 0, 0}, cnt_out, pkt); }             \
            cur_base += 64; cur_pos = 0; pkt = 0;                                           \
        }                                                                                   \
    }                                                                                       \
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

            // Pass 1: count hits per expert (compact loop, keeps qwen4_moe_route.o well below 32 KiB L1I!)
#pragma nounroll
            for (int r = 0; r < R; ++r) {
#pragma nounroll
                for (int k = 0; k < 8; ++k) {
                    const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, in0));
                    if ((unsigned int)e < 256u) exp_cnt[e] = exp_cnt[e] + 1;
                }
            }

            // Prefix sum + vectorized bin headers/padding + 256B-aligned PCIe cnt_out (ZERO udiv!)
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
                            Q4_CO_EMIT_PAIR(e, take);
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

            // Pass 2: scatter (tok_id, weight) into bin_meta & bin_w (ZERO udiv, compact loop!)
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

        // Write chunk 0 (containing cnt_out[0] = final_n) LAST so host PCIe poller sees complete metadata!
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
#undef Q4_CO_EMIT_PAIR
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x02)
    if (mode == 1) {
        // ---- Mode 1: moe_gather_bf16 (x_in [2048, R] -> x_tile [2048, cap] for bin p0) ----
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
                for (int c = 0; c < 2048; c += 256) {
                    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c,       tok, 0, 0, 0}, in0);
                    const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){c + 128, tok, 0, 0, 0}, in0);
                    v_bf16_st_tnsr((int5){c,       m, 0, 0, 0}, out0, v0);
                    v_bf16_st_tnsr((int5){c + 128, m, 0, 0, 0}, out0, v1);
                }
            } else {
#pragma nounroll
                for (int c = 0; c < 2048; c += 256) {
                    v_bf16_st_tnsr((int5){c,       m, 0, 0, 0}, out0, zbf);
                    v_bf16_st_tnsr((int5){c + 128, m, 0, 0, 0}, out0, zbf);
                }
            }
        }
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x04)
    if (mode == 2) {
        // ---- Mode 2: moe_swiglu_bf16 (h[i, m] = silu(gu[i, m]) * gu[I + i, m]; I = 512 for routed & shared!) ----
        const int I = get_dim_size(out0, 0);
        const int skip_pad = (flags >> 3) & 1;
        const int cnt = skip_pad ? s_i32_ld_g((__global__ int*)gen_addr((int5){1, p0, 0, 0, 0}, bin_meta)) : 0x7fffffff;
        const bfloat128 zbf = (bfloat128)0;

        for (int m = start[1]; m < end[1]; ++m) {
            if (skip_pad && m >= cnt) {
#pragma nounroll
                for (int c = 0; c < I; c += 128) {
                    v_bf16_st_tnsr((int5){c, m, 0, 0, 0}, out0, zbf);
                }
                continue;
            }
#pragma nounroll
            for (int c = 0; c < I; c += 256) {
                const float64_pair_t g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,           m, 0, 0, 0}, in0));
                const float64_pair_t g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 128,     m, 0, 0, 0}, in0));
                const float64_pair_t u0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + c,       m, 0, 0, 0}, in0));
                const float64_pair_t u1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + c + 128, m, 0, 0, 0}, in0));
                float64 s0e, s0o, s1e, s1o;
                DM_SILU4_F32(g0.v1, g0.v2, g1.v1, g1.v2, s0e, s0o, s1e, s1o);
                v_bf16_st_tnsr((int5){c,       m, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b((float64_pair_t){s0e * u0.v1, s0o * u0.v2}));
                v_bf16_st_tnsr((int5){c + 128, m, 0, 0, 0}, out0, v_convert_f32_to_bf16_all_b((float64_pair_t){s1e * u1.v1, s1o * u1.v2}));
            }
        }
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x08)
    if (mode == 3) {
        // ---- Mode 3: moe_scatter_add_f32 (acc[:, tok] += w * dn_tile[:, m], race-free across 24 TPCs!) ----
        const int direct_r1 = (flags >> 3) & 1;
        if (direct_r1) {
            // R = 1 zero-gather fast path: p0 = k_slot in 0..7; grid dim 1 = ct in [0..16) (128 elems/tile)
            const float64 w = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){p0, 0, 0, 0, 0}, in1));
            for (int ct = start[1]; ct < end[1]; ++ct) {
                const int c = ct << 7;
                const float128 df = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, in0), SW_LINEAR);
                const float64 a0 = v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, out0);
                const float64 a1 = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, out0);
                v_f32_st_tnsr((int5){c,      0, 0, 0, 0}, out0, v_f32_mac_b(df.v1, w, a0));
                v_f32_st_tnsr((int5){c + 64, 0, 0, 0, 0}, out0, v_f32_mac_b(df.v2, w, a1));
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
            for (int c = 0; c < 2048; c += 128) {
                const float128 df = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, in0), SW_LINEAR);
                const float64 a0 = v_f32_ld_tnsr_b((int5){c,      tok, 0, 0, 0}, out0);
                const float64 a1 = v_f32_ld_tnsr_b((int5){c + 64, tok, 0, 0, 0}, out0);
                v_f32_st_tnsr((int5){c,      tok, 0, 0, 0}, out0, v_f32_mac_b(df.v1, w, a0));
                v_f32_st_tnsr((int5){c + 64, tok, 0, 0, 0}, out0, v_f32_mac_b(df.v2, w, a1));
            }
        }
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x10)
    if (mode == 4) {
        // ---- Mode 4: moe_finalize_shared (s_gate = sigmoid(dot(x_in, w_gate)), out = to_bf16(acc + s_gate*shared_dn), zero acc!) ----
        const int w_is_f32 = (flags >> 3) & 1;
        const float64 z0 = 0.0f;
        const float128 z128 = {0};

        for (int r = start[1]; r < end[1]; ++r) {
            float64 dot_v;
            if (!w_is_f32) {
                float128 d0 = z128, d1 = z128;
#pragma nounroll
                for (int c = 0; c < 2048; c += 256) {
                    const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){c,       r, 0, 0, 0}, in0);
                    const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, in0);
                    const bfloat128 w0 = v_bf16_ld_tnsr_b((int5){c,       0, 0, 0, 0}, in1);
                    const bfloat128 w1 = v_bf16_ld_tnsr_b((int5){c + 128, 0, 0, 0, 0}, in1);
                    d0 = v_bf16_mac_acc32_b(x0, w0, d0, 0);
                    d1 = v_bf16_mac_acc32_b(x1, w1, d1, 0);
                }
                dot_v = dm_row_sum((d0.v1 + d0.v2) + (d1.v1 + d1.v2));
            } else {
                float64 d0 = z0, d1 = z0;
#pragma nounroll
                for (int c = 0; c < 2048; c += 128) {
                    const float128 xf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in0), SW_LINEAR);
                    const float64 w0 = v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, in1);
                    const float64 w1 = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, in1);
                    d0 = v_f32_mac_b(xf.v1, w0, d0);
                    d1 = v_f32_mac_b(xf.v2, w1, d1);
                }
                dot_v = dm_row_sum(d0 + d1);
            }
            const float64 s_gate = dm_sigmoid_f32(dot_v);

#pragma nounroll
            for (int c = 0; c < 2048; c += 128) {
                const float64 a0 = v_f32_ld_tnsr_b((int5){c,      r, 0, 0, 0}, out1);
                const float64 a1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, out1);
                const float128 sf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in2), SW_LINEAR);
                const float64 y0 = v_f32_mac_b(s_gate, sf.v1, a0);
                const float64 y1 = v_f32_mac_b(s_gate, sf.v2, a1);
                v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out0, dm_f32_pair_to_bf16_linear(y0, y1));
                v_f32_st_tnsr((int5){c,      r, 0, 0, 0}, out1, z0);
                v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, out1, z0);
            }
        }
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x20)
    if (mode == 5) {
        // ---- Mode 5: moe_gather_batched (1-dispatch K*cap gather + optional on-device tok_slots write!) ----
        const int b0             = p0;
        const int K              = p1;
        const int cap            = p2;
        const int use_bin_ids    = (flags >> 3) & 1;
        const int skip_zero_pad  = (flags >> 4) & 1;
        const int write_tok_slot = (flags >> 5) & 1;
        if (K <= 0 || cap <= 0) return;

        const int total = K * cap;
        const int idx_beg = start[1];
        const int idx_end = (end[1] < total) ? end[1] : total;
        if (idx_beg >= idx_end) return;

        // Zero-udiv initial (k, slot) decomposition; maintained incrementally across the loop!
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
        for (int idx = idx_beg; idx < idx_end; ++idx) {
            if (k != cached_k) {
                cached_k = k;
                cur_b = use_bin_ids
                    ? s_i32_ld_g((__global__ int*)gen_addr((int5){k, 0, 0, 0, 0}, in1))
                    : (b0 + k);
                cur_cnt = s_i32_ld_g((__global__ int*)gen_addr((int5){1, cur_b, 0, 0, 0}, bin_meta));
                if (write_tok_slot) {
                    cur_eid = s_i32_ld_g((__global__ int*)gen_addr((int5){0, cur_b, 0, 0, 0}, bin_meta));
                }
            }

            const int tok = (slot < cur_cnt)
                ? s_i32_ld_g((__global__ int*)gen_addr((int5){2 + slot, cur_b, 0, 0, 0}, bin_meta))
                : -1;

            if (tok >= 0) {
#pragma nounroll
                for (int c = 0; c < 2048; c += 512) {
                    const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c,       tok, 0, 0, 0}, in0);
                    const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){c + 128, tok, 0, 0, 0}, in0);
                    const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){c + 256, tok, 0, 0, 0}, in0);
                    const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){c + 384, tok, 0, 0, 0}, in0);
                    v_bf16_st_tnsr((int5){c,       idx, 0, 0, 0}, out0, v0);
                    v_bf16_st_tnsr((int5){c + 128, idx, 0, 0, 0}, out0, v1);
                    v_bf16_st_tnsr((int5){c + 256, idx, 0, 0, 0}, out0, v2);
                    v_bf16_st_tnsr((int5){c + 384, idx, 0, 0, 0}, out0, v3);
                }
                if (write_tok_slot) {
                    // Find unique j in 0..7 where topk_idx[j, tok] == cur_eid; write via race-free 4B STU partial!
                    int match_j = -1;
#pragma nounroll
                    for (int j = 0; j < 8; ++j) {
                        const int ej = s_i32_ld_g((__global__ int*)gen_addr((int5){j, tok, 0, 0, 0}, in2));
                        if (ej == cur_eid) { match_j = j; break; }
                    }
                    if (match_j >= 0) {
                        v_i32_st_tnsr_partial((int5){match_j, tok, 0, 0, 0}, out1, (int64)idx, 0, 0);
                    }
                }
            } else if (!skip_zero_pad) {
#pragma nounroll
                for (int c = 0; c < 2048; c += 512) {
                    v_bf16_st_tnsr((int5){c,       idx, 0, 0, 0}, out0, zbf);
                    v_bf16_st_tnsr((int5){c + 128, idx, 0, 0, 0}, out0, zbf);
                    v_bf16_st_tnsr((int5){c + 256, idx, 0, 0, 0}, out0, zbf);
                    v_bf16_st_tnsr((int5){c + 384, idx, 0, 0, 0}, out0, zbf);
                }
            }

            if (++slot == cap) { slot = 0; ++k; }
        }
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x40)
    if (mode == 6) {
        // ---- Mode 6: moe_scatter_batched (1-dispatch zero-atomic token-parallel scatter + optional shared finalize!) ----
        const int R               = (p0 > 0) ? p0 : get_dim_size(bin_meta, 1);
        const int split_c         = (p1 == 2 || p1 == 4 || p1 == 8) ? p1 : 1;
        const int c_shift         = (split_c == 8) ? 3 : (split_c == 4) ? 2 : (split_c == 2) ? 1 : 0;
        const int c_mask          = split_c - 1;
        const int c_chunk         = 2048 >> c_shift;
        const int do_finalize     = (flags >> 3) & 1;
        const int w_is_f32        = (flags >> 4) & 1;
        const int is_first_wave   = (flags >> 5) & 1;
        const int reset_tok_slots = ((flags >> 6) & 1) & (split_c == 1);
        const int zero_acc_on_fin = (flags >> 7) & 1;

        const int total_items = R << c_shift;
        const int it_end = (end[1] < total_items) ? end[1] : total_items;
        const float64 z0 = 0.0f;
        const float128 z128 = {0};
        const int64 neg1_v = (int64)-1;

#pragma nounroll
        for (int item = start[1]; item < it_end; ++item) {
            const int r      = item >> c_shift;
            const int c_part = item & c_mask;
            const int c_beg  = c_part * c_chunk;
            const int c_end  = c_beg + c_chunk;

            // Load active (flat_idx, weight) pairs for token r in this wave
            int sl[8];
            float ws[8];
            int n_hit = 0;
#pragma nounroll
            for (int j = 0; j < 8; ++j) {
                const int fi = s_i32_ld_g((__global__ int*)gen_addr((int5){j, r, 0, 0, 0}, bin_meta));
                if (fi >= 0) {
                    sl[n_hit] = fi;
                    ws[n_hit] = s_f32_ld_g((__global__ float*)gen_addr((int5){j, r, 0, 0, 0}, bin_w));
                    ++n_hit;
                }
            }
            if (reset_tok_slots && n_hit > 0) {
                v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, bin_meta, neg1_v, 7, 0);
            }

            // Fast skip: token has ZERO hits in this intermediate wave -> zero HBM/SRAM acc traffic!
            if (n_hit == 0 && !do_finalize && !is_first_wave) continue;

            float64 s_gate = z0;
            if (do_finalize) {
                float64 dot_v;
                if (!w_is_f32) {
                    float128 d0 = z128, d1 = z128;
#pragma nounroll
                    for (int c = 0; c < 2048; c += 256) {
                        const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){c,       r, 0, 0, 0}, in1);
                        const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, in1);
                        const bfloat128 w0 = v_bf16_ld_tnsr_b((int5){c,       0, 0, 0, 0}, in2);
                        const bfloat128 w1 = v_bf16_ld_tnsr_b((int5){c + 128, 0, 0, 0, 0}, in2);
                        d0 = v_bf16_mac_acc32_b(x0, w0, d0, 0);
                        d1 = v_bf16_mac_acc32_b(x1, w1, d1, 0);
                    }
                    dot_v = dm_row_sum((d0.v1 + d0.v2) + (d1.v1 + d1.v2));
                } else {
                    float64 d0 = z0, d1 = z0;
#pragma nounroll
                    for (int c = 0; c < 2048; c += 128) {
                        const float128 xf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, in1), SW_LINEAR);
                        const float64 w0 = v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, in2);
                        const float64 w1 = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, in2);
                        d0 = v_f32_mac_b(xf.v1, w0, d0);
                        d1 = v_f32_mac_b(xf.v2, w1, d1);
                    }
                    dot_v = dm_row_sum(d0 + d1);
                }
                s_gate = dm_sigmoid_f32(dot_v);
            }

            // 256-channel (4x float64) vector loop: 1 acc read + n_hit FMAs + 1 store!
#pragma nounroll
            for (int c = c_beg; c < c_end; c += 256) {
                float64 a0 = z0, a1 = z0, a2 = z0, a3 = z0;
                if (!is_first_wave) {
                    a0 = v_f32_ld_tnsr_b((int5){c,       r, 0, 0, 0}, out1);
                    a1 = v_f32_ld_tnsr_b((int5){c + 64,  r, 0, 0, 0}, out1);
                    a2 = v_f32_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, out1);
                    a3 = v_f32_ld_tnsr_b((int5){c + 192, r, 0, 0, 0}, out1);
                }
#pragma nounroll
                for (int h = 0; h < n_hit; ++h) {
                    const int fi = sl[h];
                    const float64 wv = (float64)ws[h];
                    const float128 d0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c,       fi, 0, 0, 0}, in0), SW_LINEAR);
                    const float128 d1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c + 128, fi, 0, 0, 0}, in0), SW_LINEAR);
                    a0 = v_f32_mac_b(d0.v1, wv, a0);
                    a1 = v_f32_mac_b(d0.v2, wv, a1);
                    a2 = v_f32_mac_b(d1.v1, wv, a2);
                    a3 = v_f32_mac_b(d1.v2, wv, a3);
                }
                if (do_finalize) {
                    const float128 sf0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c,       r, 0, 0, 0}, cnt_out), SW_LINEAR);
                    const float128 sf1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, cnt_out), SW_LINEAR);
                    a0 = v_f32_mac_b(s_gate, sf0.v1, a0);
                    a1 = v_f32_mac_b(s_gate, sf0.v2, a1);
                    a2 = v_f32_mac_b(s_gate, sf1.v1, a2);
                    a3 = v_f32_mac_b(s_gate, sf1.v2, a3);
                    v_bf16_st_tnsr((int5){c,       r, 0, 0, 0}, out0, dm_f32_pair_to_bf16_linear(a0, a1));
                    v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, out0, dm_f32_pair_to_bf16_linear(a2, a3));
                    if (!is_first_wave && zero_acc_on_fin) {
                        v_f32_st_tnsr((int5){c,       r, 0, 0, 0}, out1, z0);
                        v_f32_st_tnsr((int5){c + 64,  r, 0, 0, 0}, out1, z0);
                        v_f32_st_tnsr((int5){c + 128, r, 0, 0, 0}, out1, z0);
                        v_f32_st_tnsr((int5){c + 192, r, 0, 0, 0}, out1, z0);
                    }
                } else {
                    v_f32_st_tnsr((int5){c,       r, 0, 0, 0}, out1, a0);
                    v_f32_st_tnsr((int5){c + 64,  r, 0, 0, 0}, out1, a1);
                    v_f32_st_tnsr((int5){c + 128, r, 0, 0, 0}, out1, a2);
                    v_f32_st_tnsr((int5){c + 192, r, 0, 0, 0}, out1, a3);
                }
            }
        }
        return;
    }
#endif

#if (Q4_MOE_MODE_MASK & 0x80)
    if (mode == 7) {
        // ---- Mode 7: moe_r1_sum8_finalize (1-dispatch R=1 sum8 + shared_finalize, 16 TPCs, ZERO acc HBM, ZERO ld_g!) ----
        const int w_is_f32 = (flags >> 3) & 1;
        const float64 z0 = 0.0f;
        const float128 z128 = {0};

        // Load all 8 routing weights in ONE vector load + broadcast w0..w7 purely in VRF (ZERO s_f32_ld_g!)
        float64 wvec = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, in1);
        wvec = v_f32_mov_dual_group_all_b(wvec, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), wvec);
        const float64 w0 = v_f32_shuffle_b(wvec, (uchar256)128, 0, wvec);
        const float64 w1 = v_f32_shuffle_b(wvec, (uchar256)129, 0, wvec);
        const float64 w2 = v_f32_shuffle_b(wvec, (uchar256)130, 0, wvec);
        const float64 w3 = v_f32_shuffle_b(wvec, (uchar256)131, 0, wvec);
        const float64 w4 = v_f32_shuffle_b(wvec, (uchar256)132, 0, wvec);
        const float64 w5 = v_f32_shuffle_b(wvec, (uchar256)133, 0, wvec);
        const float64 w6 = v_f32_shuffle_b(wvec, (uchar256)134, 0, wvec);
        const float64 w7 = v_f32_shuffle_b(wvec, (uchar256)135, 0, wvec);

        // Compute s_gate = sigmoid(dot(x_in[2048], shared_gate_w[2048])) locally on each TPC (~40 cycles, zero sync!)
        float64 dot_v;
        if (!w_is_f32) {
            float128 d0 = z128, d1 = z128;
#pragma nounroll
            for (int c = 0; c < 2048; c += 256) {
                const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){c,       0, 0, 0, 0}, in2);
                const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){c + 128, 0, 0, 0, 0}, in2);
                const bfloat128 g0 = v_bf16_ld_tnsr_b((int5){c,       0, 0, 0, 0}, bin_meta);
                const bfloat128 g1 = v_bf16_ld_tnsr_b((int5){c + 128, 0, 0, 0, 0}, bin_meta);
                d0 = v_bf16_mac_acc32_b(x0, g0, d0, 0);
                d1 = v_bf16_mac_acc32_b(x1, g1, d1, 0);
            }
            dot_v = dm_row_sum((d0.v1 + d0.v2) + (d1.v1 + d1.v2));
        } else {
            float64 d0 = z0, d1 = z0;
#pragma nounroll
            for (int c = 0; c < 2048; c += 128) {
                const float128 xf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, in2), SW_LINEAR);
                const float64 g0 = v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, bin_meta);
                const float64 g1 = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, bin_meta);
                d0 = v_f32_mac_b(xf.v1, g0, d0);
                d1 = v_f32_mac_b(xf.v2, g1, d1);
            }
            dot_v = dm_row_sum(d0 + d1);
        }
        const float64 s_gate = dm_sigmoid_f32(dot_v);

        // Interleaved 1-op BF16<->F32 (100% elementwise across 128 channels -> ZERO linear pack overhead!)
        const int ct_end = (end[1] < 16) ? end[1] : 16;
#pragma nounroll
        for (int ct = start[1]; ct < ct_end; ++ct) {
            const int c = ct << 7;
            const float64_pair_t sf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, bin_w));
            const float64_pair_t r0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, in0));
            const float64_pair_t r1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 1, 0, 0, 0}, in0));
            const float64_pair_t r2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 2, 0, 0, 0}, in0));
            const float64_pair_t r3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 3, 0, 0, 0}, in0));
            float64 ae0 = s_gate * sf.v1;
            float64 ao0 = s_gate * sf.v2;
            float64 ae1 = r0.v1 * w0;
            float64 ao1 = r0.v2 * w0;
            ae0 = v_f32_mac_b(r1.v1, w1, ae0); ao0 = v_f32_mac_b(r1.v2, w1, ao0);
            ae1 = v_f32_mac_b(r2.v1, w2, ae1); ao1 = v_f32_mac_b(r2.v2, w2, ao1);
            ae0 = v_f32_mac_b(r3.v1, w3, ae0); ao0 = v_f32_mac_b(r3.v2, w3, ao0);

            const float64_pair_t r4 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 4, 0, 0, 0}, in0));
            const float64_pair_t r5 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 5, 0, 0, 0}, in0));
            const float64_pair_t r6 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 6, 0, 0, 0}, in0));
            const float64_pair_t r7 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 7, 0, 0, 0}, in0));
            ae1 = v_f32_mac_b(r4.v1, w4, ae1); ao1 = v_f32_mac_b(r4.v2, w4, ao1);
            ae0 = v_f32_mac_b(r5.v1, w5, ae0); ao0 = v_f32_mac_b(r5.v2, w5, ao0);
            ae1 = v_f32_mac_b(r6.v1, w6, ae1); ao1 = v_f32_mac_b(r6.v2, w6, ao1);
            ae0 = v_f32_mac_b(r7.v1, w7, ae0); ao0 = v_f32_mac_b(r7.v2, w7, ao0);

            v_bf16_st_tnsr((int5){c, 0, 0, 0, 0}, out0,
                           v_convert_f32_to_bf16_all_b((float64_pair_t){ae0 + ae1, ao0 + ao1}));
        }
        return;
    }
#endif
}
