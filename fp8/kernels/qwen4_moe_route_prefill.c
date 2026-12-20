// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Prefill 24-TPC Parallel Router Top-8 Softmax Renorm + Fused Shared-Expert SwiGLU & Gate.
//
// All 24 TPCs process contiguous token slices [t_beg, t_end) across T = 64..2048:
//   - Exact FP32 softmax + top-8 selection (lowest-index tie-breaking) + renorm -> topk_ids [8, T], topk_wts [8, T]
//   - When do_shared != 0: simultaneously computes sh_gate_scalar = sigmoid(dot(x[t], sh_gate_w)) and
//     pre-gated sh_act [512, T] = bf16(sh_gate_scalar * SiLU(sh_gu[:512, t]) * sh_gu[512:, t])!
//
// Tensors (TPC dims, fastest first):
//   0  router_logits  F32   [256, T]
//   1  x              BF16  [2048, T]
//   2  sh_gate_w      F32   [2048]
//   3  sh_gu          BF16  [1024, T]
//   4  topk_ids       I32   [8, T]
//   5  topk_wts       F32   [8, T]
//   6  sh_act         BF16  [512, T]
// SRFs:
//   0  int do_shared  (1 = compute sh_act alongside routing, 0 = route only)
//   1  int n_tpcs     (0 => 24)
#pragma clang fp contract(off)

#include "direct_math.h"

static inline float64 q4p_row_max_m(float64 v, uchar256 c4, uchar256 c2, uchar256 c1) {
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, c4, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, c2, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, c1, 0, v));
    return v;
}

static inline float64 q4p_row_sum_m(float64 v, uchar256 c4, uchar256 c2, uchar256 c1) {
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v);
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v);
    v += v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    v += v_f32_shuffle_b(v, c4, 0, v);
    v += v_f32_shuffle_b(v, c2, 0, v);
    v += v_f32_shuffle_b(v, c1, 0, v);
    return v;
}

static inline int64 q4p_row_min_i32_m(int64 v, uchar256 c4, uchar256 c2, uchar256 c1) {
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v));
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v));
    v = v_i32_min_b(v, v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, c4, 0, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, c2, 0, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, c1, 0, v));
    return v;
}

__local__ float64 q4p_sh_w[32];  // 2048 F32 = 8 KiB VLM cache (load sh_gate_w ONCE per TPC!)

void main(tensor router_logits, tensor x, tensor sh_gate_w, tensor sh_gu,
          tensor topk_ids, tensor topk_wts, tensor sh_act,
          int do_shared, int n_tpcs_srf) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int T = get_dim_size(router_logits, 1);
    const int t_beg = (T * tid) / n_tpcs;
    const int t_end = (T * (tid + 1)) / n_tpcs;
    if (t_beg >= t_end) return;

    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8 = lid & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4u);
    const uchar256 c2 = *((const uchar256*)&c2u);
    const uchar256 c1 = *((const uchar256*)&c1u);

    const int64 l0 = (int64)lid;
    const int64 l1 = l0 + 64;
    const int64 l2 = l0 + 128;
    const int64 l3 = l0 + 192;
    const float64 ninf = as_float64((int64)0xff800000);
    const bool64 in_k = v_i32_cmp_less_b(l0, 8);

    const int T_sh = do_shared ? get_dim_size(sh_act, 1) : 0;
    if (do_shared && t_beg < T_sh) {
#pragma nounroll
        for (int i = 0; i < 32; ++i) {
            q4p_sh_w[i] = v_f32_ld_tnsr_b((int5){i << 6, 0, 0, 0, 0}, sh_gate_w);
        }
    }

#pragma nounroll
    for (int r = t_beg; r < t_end; ++r) {
        // 1. Exact FP32 Top-8 + Softmax Renorm
        float64 v0 = v_f32_ld_tnsr_b((int5){0,   r, 0, 0, 0}, router_logits);
        float64 v1 = v_f32_ld_tnsr_b((int5){64,  r, 0, 0, 0}, router_logits);
        float64 v2 = v_f32_ld_tnsr_b((int5){128, r, 0, 0, 0}, router_logits);
        float64 v3 = v_f32_ld_tnsr_b((int5){192, r, 0, 0, 0}, router_logits);

        float64 top_vals = 0.0f;
        int64 top_ids = 0;
        float64 max_val = 0.0f;

#pragma nounroll
        for (int k = 0; k < 8; ++k) {
            const bool64 g1 = v_f32_cmp_grt_b(v1, v0);
            const float64 m01 = v_f32_mov_vb(v1, 0, v0, g1, 0);
            const int64 e01 = v_i32_mov_vb(l1, 0, l0, g1, 0);

            const bool64 g3 = v_f32_cmp_grt_b(v3, v2);
            const float64 m23 = v_f32_mov_vb(v3, 0, v2, g3, 0);
            const int64 e23 = v_i32_mov_vb(l3, 0, l2, g3, 0);

            const bool64 g23 = v_f32_cmp_grt_b(m23, m01);
            const float64 mx = v_f32_mov_vb(m23, 0, m01, g23, 0);
            const int64 col_e = v_i32_mov_vb(e23, 0, e01, g23, 0);

            const float64 best_v = q4p_row_max_m(mx, c4, c2, c1);
            const bool64 eq = v_f32_cmp_eq_b(mx, best_v);
            const int64 best_e = q4p_row_min_i32_m(v_i32_mov_vb(col_e, 0, (int64)1024, eq, 0), c4, c2, c1);

            if (k == 0) max_val = best_v;
            const bool64 is_k = v_i32_cmp_eq_b(l0, k);
            top_vals = v_f32_mov_vb(best_v, 0, top_vals, is_k, 0);
            top_ids = v_i32_mov_vb(best_e, 0, top_ids, is_k, 0);

            v0 = v_f32_mov_vb(ninf, 0, v0, v_i32_cmp_eq_b(l0, best_e), 0);
            v1 = v_f32_mov_vb(ninf, 0, v1, v_i32_cmp_eq_b(l1, best_e), 0);
            v2 = v_f32_mov_vb(ninf, 0, v2, v_i32_cmp_eq_b(l2, best_e), 0);
            v3 = v_f32_mov_vb(ninf, 0, v3, v_i32_cmp_eq_b(l3, best_e), 0);
        }

        v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, topk_ids, top_ids, 7, 0);
        const float64 ex = v_f32_mov_vb(dm_exp_f32(top_vals - max_val), 0, (float64)0.0f, in_k, 0);
        const float64 wts = ex * dm_rcp(q4p_row_sum_m(ex, c4, c2, c1));
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, topk_wts, wts, 7, 0);

        // 2. Optional Fused Shared-Expert Gate + Pre-Gated SwiGLU (using VLM-cached sh_gate_w!)
        if (do_shared && r < T_sh) {
            float64 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma nounroll
            for (int blk = 0; blk < 8; ++blk) {
                const int c = blk << 8;
                const int wv = blk << 2;
                const float128 x0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c,       r, 0, 0, 0}, x), SW_LINEAR);
                const float128 x1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, x), SW_LINEAR);
                acc0 = v_f32_mac_b(x0.v1, q4p_sh_w[wv + 0], acc0);
                acc1 = v_f32_mac_b(x0.v2, q4p_sh_w[wv + 1], acc1);
                acc2 = v_f32_mac_b(x1.v1, q4p_sh_w[wv + 2], acc2);
                acc3 = v_f32_mac_b(x1.v2, q4p_sh_w[wv + 3], acc3);
            }
            const float64 gate_sc = dm_sigmoid_f32(q4p_row_sum_m((acc0 + acc1) + (acc2 + acc3), c4, c2, c1));

            const float64_pair_t g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, sh_gu));
            const float64_pair_t g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, sh_gu));
            const float64_pair_t u0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){512, r, 0, 0, 0}, sh_gu));
            const float64_pair_t u1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){640, r, 0, 0, 0}, sh_gu));
            float64 s0, s1, s2, s3;
            DM_SILU4_F32(g0.v1, g0.v2, g1.v1, g1.v2, s0, s1, s2, s3);
            v_bf16_st_tnsr((int5){0,   r, 0, 0, 0}, sh_act,
                           v_convert_f32_to_bf16_all_b((float64_pair_t){(s0 * u0.v1) * gate_sc, (s1 * u0.v2) * gate_sc}));
            v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, sh_act,
                           v_convert_f32_to_bf16_all_b((float64_pair_t){(s2 * u1.v1) * gate_sc, (s3 * u1.v2) * gate_sc}));

            const float64_pair_t g2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, sh_gu));
            const float64_pair_t g3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, sh_gu));
            const float64_pair_t u2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){768, r, 0, 0, 0}, sh_gu));
            const float64_pair_t u3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){896, r, 0, 0, 0}, sh_gu));
            DM_SILU4_F32(g2.v1, g2.v2, g3.v1, g3.v2, s0, s1, s2, s3);
            v_bf16_st_tnsr((int5){256, r, 0, 0, 0}, sh_act,
                           v_convert_f32_to_bf16_all_b((float64_pair_t){(s0 * u2.v1) * gate_sc, (s1 * u2.v2) * gate_sc}));
            v_bf16_st_tnsr((int5){384, r, 0, 0, 0}, sh_act,
                           v_convert_f32_to_bf16_all_b((float64_pair_t){(s2 * u3.v1) * gate_sc, (s3 * u3.v2) * gate_sc}));
        }
    }
}
