// SPDX-License-Identifier: Apache-2.0
// Track 2 Decode V3 Kernel: Parallel Router Top-8 Softmax (PCIe zero-copy `topk_ids`)
// + Parallel Shared-Expert Pre-Gated SwiGLU (with optional FP8 `sh_w13` descale)!
//
// Replaces BOTH `opt_dec_moe_route_p1` AND `opt_dec_v2_moe_lpt_b64` in Hybrid MME+TPC Batched MoE:
//   - items 0..T-1    : exact FP32 Top-8 + Softmax + Renorm (`topk_ids` written directly to PCIe host RAM!)
//   - items T..2T-1   : exact FP32 Shared-Expert `gate_sc` + `sh_gu` (with FP8 descale) -> `sh_act`
//
// Tensors (9 <= 16 TPC limit, dim 0 fastest):
//   0  router_logits  F32   [256, T]
//   1  x              BF16  [2048, T]
//   2  sh_gate_w      F32   [2048]
//   3  sh_gu          BF16  [1024, T]
//   4  u_s            F32   [64, T]
//   5  sh_w13_sint    F32   [1024]
//   6  topk_ids       I32   [8, T]     (bound directly to PCIe host VA!)
//   7  topk_wts       F32   [8, T]
//   8  sh_act         BF16  [512, T]
// SRFs (1): S0 int flags (bit 0 = do_shared, bit 1 = descale_sh_gu)
// Grid: dim 1 = item in [0 .. (do_shared ? 2*T : T)) on 24 TPCs.
#pragma clang fp contract(off)

#include "direct_math.h"

static inline float64 v3rs_row_max(float64 v, uchar256 c4, uchar256 c2, uchar256 c1) {
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, c4, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, c2, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, c1, 0, v));
    return v;
}

static inline float64 v3rs_row_sum(float64 v, uchar256 c4, uchar256 c2, uchar256 c1) {
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v);
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v);
    v += v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    v += v_f32_shuffle_b(v, c4, 0, v);
    v += v_f32_shuffle_b(v, c2, 0, v);
    v += v_f32_shuffle_b(v, c1, 0, v);
    return v;
}

static inline int64 v3rs_row_min_i32(int64 v, uchar256 c4, uchar256 c2, uchar256 c1) {
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v));
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v));
    v = v_i32_min_b(v, v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, c4, 0, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, c2, 0, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, c1, 0, v));
    return v;
}

void main(tensor router_logits, tensor x, tensor sh_gate_w, tensor sh_gu,
          tensor u_s, tensor sh_w13_sint,
          tensor topk_ids, tensor topk_wts, tensor sh_act,
          int flags) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int T = get_dim_size(router_logits, 1);
    const int do_shared  = flags & 1;
    const int descale_sh = (flags >> 1) & 1;

    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8 = lid & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4u);
    const uchar256 c2 = *((const uchar256*)&c2u);
    const uchar256 c1 = *((const uchar256*)&c1u);

    const int64 l0 = (int64)lid, l1 = l0 + 64, l2 = l0 + 128, l3 = l0 + 192;
    const float64 ninf = as_float64((int64)0xff800000);
    const bool64 in_k = v_i32_cmp_less_b(l0, 8);

#pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        if (item < T) {
            const int r = item;
            float64 v0 = v_f32_ld_tnsr_b((int5){0,   r, 0, 0, 0}, router_logits);
            float64 v1 = v_f32_ld_tnsr_b((int5){64,  r, 0, 0, 0}, router_logits);
            float64 v2 = v_f32_ld_tnsr_b((int5){128, r, 0, 0, 0}, router_logits);
            float64 v3 = v_f32_ld_tnsr_b((int5){192, r, 0, 0, 0}, router_logits);
            float64 top_vals = 0.0f, max_val = 0.0f;
            int64   top_ids = 0;
#pragma clang loop unroll(disable)
            for (int k = 0; k < 8; ++k) {
                const bool64 g1 = v_f32_cmp_grt_b(v1, v0);
                const float64 m01 = v_f32_mov_vb(v1, 0, v0, g1, 0);
                const int64 e01 = v_i32_mov_vb(l1, 0, l0, g1, 0);
                const bool64 g3 = v_f32_cmp_grt_b(v3, v2);
                const float64 m23 = v_f32_mov_vb(v3, 0, v2, g3, 0);
                const int64 e23 = v_i32_mov_vb(l3, 0, l2, g3, 0);
                const bool64 g23 = v_f32_cmp_grt_b(m23, m01);
                const float64 mx = v_f32_mov_vb(m23, 0, m01, g23, 0);
                const int64 ce = v_i32_mov_vb(e23, 0, e01, g23, 0);

                const float64 bv = v3rs_row_max(mx, c4, c2, c1);
                const int64 be = v3rs_row_min_i32(v_i32_mov_vb(ce, 0, (int64)1024, v_f32_cmp_eq_b(mx, bv), 0), c4, c2, c1);
                if (k == 0) max_val = bv;
                const bool64 is_k = v_i32_cmp_eq_b(l0, k);
                top_vals = v_f32_mov_vb(bv, 0, top_vals, is_k, 0);
                top_ids  = v_i32_mov_vb(be, 0, top_ids,  is_k, 0);
                v0 = v_f32_mov_vb(ninf, 0, v0, v_i32_cmp_eq_b(l0, be), 0);
                v1 = v_f32_mov_vb(ninf, 0, v1, v_i32_cmp_eq_b(l1, be), 0);
                v2 = v_f32_mov_vb(ninf, 0, v2, v_i32_cmp_eq_b(l2, be), 0);
                v3 = v_f32_mov_vb(ninf, 0, v3, v_i32_cmp_eq_b(l3, be), 0);
            }
            v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, topk_ids, top_ids, 7, 0);
            const float64 ex = v_f32_mov_vb(dm_exp_f32(top_vals - max_val), 0, (float64)0.0f, in_k, 0);
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, topk_wts, ex * dm_rcp(v3rs_row_sum(ex, c4, c2, c1)), 7, 0);
        } else if (do_shared) {
            const int tok = item - T;
            float64 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma nounroll
            for (int c = 0; c < 2048; c += 256) {
                const float128 x0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c,       tok, 0, 0, 0}, x), SW_LINEAR);
                const float128 x1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c + 128, tok, 0, 0, 0}, x), SW_LINEAR);
                acc0 = v_f32_mac_b(x0.v1, v_f32_ld_tnsr_b((int5){c,       0, 0, 0, 0}, sh_gate_w), acc0);
                acc1 = v_f32_mac_b(x0.v2, v_f32_ld_tnsr_b((int5){c + 64,  0, 0, 0, 0}, sh_gate_w), acc1);
                acc2 = v_f32_mac_b(x1.v1, v_f32_ld_tnsr_b((int5){c + 128, 0, 0, 0, 0}, sh_gate_w), acc2);
                acc3 = v_f32_mac_b(x1.v2, v_f32_ld_tnsr_b((int5){c + 192, 0, 0, 0, 0}, sh_gate_w), acc3);
            }
            const float64 gate_sc = dm_sigmoid_f32(v3rs_row_sum((acc0 + acc1) + (acc2 + acc3), c4, c2, c1));
            const float64 sa = descale_sh ? v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, tok, 0, 0, 0}, u_s), 0) : (float64)1.0f;

#pragma nounroll
            for (int c = 0; c < 512; c += 256) {
                float64_pair_t g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,             tok, 0, 0, 0}, sh_gu));
                float64_pair_t g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 128,       tok, 0, 0, 0}, sh_gu));
                float64_pair_t u0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){512 + c,       tok, 0, 0, 0}, sh_gu));
                float64_pair_t u1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){512 + c + 128, tok, 0, 0, 0}, sh_gu));
                if (descale_sh) {
                    g0.v1 *= sa * v_f32_ld_tnsr_b((int5){c,             0, 0, 0, 0}, sh_w13_sint);
                    g0.v2 *= sa * v_f32_ld_tnsr_b((int5){c + 64,        0, 0, 0, 0}, sh_w13_sint);
                    g1.v1 *= sa * v_f32_ld_tnsr_b((int5){c + 128,       0, 0, 0, 0}, sh_w13_sint);
                    g1.v2 *= sa * v_f32_ld_tnsr_b((int5){c + 192,       0, 0, 0, 0}, sh_w13_sint);
                    u0.v1 *= sa * v_f32_ld_tnsr_b((int5){512 + c,       0, 0, 0, 0}, sh_w13_sint);
                    u0.v2 *= sa * v_f32_ld_tnsr_b((int5){512 + c + 64,  0, 0, 0, 0}, sh_w13_sint);
                    u1.v1 *= sa * v_f32_ld_tnsr_b((int5){512 + c + 128, 0, 0, 0, 0}, sh_w13_sint);
                    u1.v2 *= sa * v_f32_ld_tnsr_b((int5){512 + c + 192, 0, 0, 0, 0}, sh_w13_sint);
                }
                float64 s0, s1, s2, s3;
                DM_SILU4_F32(g0.v1, g0.v2, g1.v1, g1.v2, s0, s1, s2, s3);
                const float64_pair_t y0 = {(s0 * u0.v1) * gate_sc, (s1 * u0.v2) * gate_sc};
                const float64_pair_t y1 = {(s2 * u1.v1) * gate_sc, (s3 * u1.v2) * gate_sc};
                v_bf16_st_tnsr((int5){c,       tok, 0, 0, 0}, sh_act, v_convert_f32_to_bf16_all_b(y0));
                v_bf16_st_tnsr((int5){c + 128, tok, 0, 0, 0}, sh_act, v_convert_f32_to_bf16_all_b(y1));
            }
        }
    }
}
