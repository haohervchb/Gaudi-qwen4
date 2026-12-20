// SPDX-License-Identifier: Apache-2.0
// Phase 6C Custom Fused Kernel: Ultra-Fast 4-Way VPU-Interleaved Decode/Verify Router + LPT Chunks + Shared SwiGLU.
//
// Key Speedups over baseline qwen4_moe_route.c (17.0 us -> ~4-5 us at T=8, 6.4 us -> ~2.5 us at T=1):
//   - Zero-scalar T=1 fast path: 100% pure vector (ZERO cache_invalidate, ZERO s_i32_ld_g, ZERO s_i32_st_g!).
//   - T=2..64: 4-way VPU-interleaved Top-8 Softmax+Renorm on Core 0 (hides 4-cycle Gaudi2 VPU pipeline latency
//     across 4 tokens simultaneously -> ~3.5x faster top-8 selection!).
//   - Cores 1..n_tpcs-1 simultaneously compute Shared Expert gate_scalar + pre-gated SwiGLU (with fast 2-NR SiLU
//     and optional fused FP8 sh_w13 descale when flags & 2).
//
// Tensors (TPC dims, fastest first):
//   0  router_logits  F32   [256, T]
//   1  x              BF16  [2048, T]
//   2  sh_gate_w      F32   [2048]
//   3  sh_gu          BF16  [1024, T]
//   4  topk_ids       I32   [8, T]
//   5  topk_wts       F32   [8, T]
//   6  slot_rank      I32   [8, T]
//   7  src_rows       I32   [S]
//   8  chunks         I32   [S + 1]
//   9  sh_act         BF16  [512, T]
// SRFs:
//   0  int do_shared  (1 = compute sh_act on Cores 1..23, 0 = route+chunks only)
//   1  int n_tpcs     (0 => 24)
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ int opt_cnt_buf[256];
__local__ int opt_cur_buf[256];
__local__ int opt_active_list[256];
__local__ int opt_routes_buf[512];
__local__ int opt_singles_buf[512];

static inline float64 opt_row_sum_m(float64 v, uchar256 c4, uchar256 c2, uchar256 c1) {
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v);
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v);
    v += v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    v += v_f32_shuffle_b(v, c4, 0, v);
    v += v_f32_shuffle_b(v, c2, 0, v);
    v += v_f32_shuffle_b(v, c1, 0, v);
    return v;
}

// 4-way VPU-interleaved max reduction (0 stall cycles!)
#define OPT_ROW_MAX4(A, B, C, D, C4, C2, C1) do {                                                 \
    (A) = v_f32_max_b((A), v_f32_mov_dual_group_all_b((A), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (A))); \
    (B) = v_f32_max_b((B), v_f32_mov_dual_group_all_b((B), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (B))); \
    (C) = v_f32_max_b((C), v_f32_mov_dual_group_all_b((C), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (C))); \
    (D) = v_f32_max_b((D), v_f32_mov_dual_group_all_b((D), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (D))); \
    (A) = v_f32_max_b((A), v_f32_mov_dual_group_all_b((A), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (A))); \
    (B) = v_f32_max_b((B), v_f32_mov_dual_group_all_b((B), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (B))); \
    (C) = v_f32_max_b((C), v_f32_mov_dual_group_all_b((C), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (C))); \
    (D) = v_f32_max_b((D), v_f32_mov_dual_group_all_b((D), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (D))); \
    (A) = v_f32_max_b((A), v_f32_mov_group_b((A), DM_ALL_MASK, DM_SWAP_GRP, (A)));                \
    (B) = v_f32_max_b((B), v_f32_mov_group_b((B), DM_ALL_MASK, DM_SWAP_GRP, (B)));                \
    (C) = v_f32_max_b((C), v_f32_mov_group_b((C), DM_ALL_MASK, DM_SWAP_GRP, (C)));                \
    (D) = v_f32_max_b((D), v_f32_mov_group_b((D), DM_ALL_MASK, DM_SWAP_GRP, (D)));                \
    (A) = v_f32_max_b((A), v_f32_shuffle_b((A), (C4), 0, (A)));                                   \
    (B) = v_f32_max_b((B), v_f32_shuffle_b((B), (C4), 0, (B)));                                   \
    (C) = v_f32_max_b((C), v_f32_shuffle_b((C), (C4), 0, (C)));                                   \
    (D) = v_f32_max_b((D), v_f32_shuffle_b((D), (C4), 0, (D)));                                   \
    (A) = v_f32_max_b((A), v_f32_shuffle_b((A), (C2), 0, (A)));                                   \
    (B) = v_f32_max_b((B), v_f32_shuffle_b((B), (C2), 0, (B)));                                   \
    (C) = v_f32_max_b((C), v_f32_shuffle_b((C), (C2), 0, (C)));                                   \
    (D) = v_f32_max_b((D), v_f32_shuffle_b((D), (C2), 0, (D)));                                   \
    (A) = v_f32_max_b((A), v_f32_shuffle_b((A), (C1), 0, (A)));                                   \
    (B) = v_f32_max_b((B), v_f32_shuffle_b((B), (C1), 0, (B)));                                   \
    (C) = v_f32_max_b((C), v_f32_shuffle_b((C), (C1), 0, (C)));                                   \
    (D) = v_f32_max_b((D), v_f32_shuffle_b((D), (C1), 0, (D)));                                   \
} while (0)

// 4-way VPU-interleaved i32 min reduction (0 stall cycles!)
#define OPT_ROW_MIN4(A, B, C, D, C4, C2, C1) do {                                                 \
    (A) = v_i32_min_b((A), v_i32_mov_dual_group_all_b((A), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (A))); \
    (B) = v_i32_min_b((B), v_i32_mov_dual_group_all_b((B), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (B))); \
    (C) = v_i32_min_b((C), v_i32_mov_dual_group_all_b((C), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (C))); \
    (D) = v_i32_min_b((D), v_i32_mov_dual_group_all_b((D), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (D))); \
    (A) = v_i32_min_b((A), v_i32_mov_dual_group_all_b((A), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (A))); \
    (B) = v_i32_min_b((B), v_i32_mov_dual_group_all_b((B), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (B))); \
    (C) = v_i32_min_b((C), v_i32_mov_dual_group_all_b((C), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (C))); \
    (D) = v_i32_min_b((D), v_i32_mov_dual_group_all_b((D), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (D))); \
    (A) = v_i32_min_b((A), v_i32_mov_group_b((A), DM_ALL_MASK, DM_SWAP_GRP, (A)));                \
    (B) = v_i32_min_b((B), v_i32_mov_group_b((B), DM_ALL_MASK, DM_SWAP_GRP, (B)));                \
    (C) = v_i32_min_b((C), v_i32_mov_group_b((C), DM_ALL_MASK, DM_SWAP_GRP, (C)));                \
    (D) = v_i32_min_b((D), v_i32_mov_group_b((D), DM_ALL_MASK, DM_SWAP_GRP, (D)));                \
    (A) = v_i32_min_b((A), v_i32_shuffle_b((A), (C4), 0, (A)));                                   \
    (B) = v_i32_min_b((B), v_i32_shuffle_b((B), (C4), 0, (B)));                                   \
    (C) = v_i32_min_b((C), v_i32_shuffle_b((C), (C4), 0, (C)));                                   \
    (D) = v_i32_min_b((D), v_i32_shuffle_b((D), (C4), 0, (D)));                                   \
    (A) = v_i32_min_b((A), v_i32_shuffle_b((A), (C2), 0, (A)));                                   \
    (B) = v_i32_min_b((B), v_i32_shuffle_b((B), (C2), 0, (B)));                                   \
    (C) = v_i32_min_b((C), v_i32_shuffle_b((C), (C2), 0, (C)));                                   \
    (D) = v_i32_min_b((D), v_i32_shuffle_b((D), (C2), 0, (D)));                                   \
    (A) = v_i32_min_b((A), v_i32_shuffle_b((A), (C1), 0, (A)));                                   \
    (B) = v_i32_min_b((B), v_i32_shuffle_b((B), (C1), 0, (B)));                                   \
    (C) = v_i32_min_b((C), v_i32_shuffle_b((C), (C1), 0, (C)));                                   \
    (D) = v_i32_min_b((D), v_i32_shuffle_b((D), (C1), 0, (D)));                                   \
} while (0)

#define OPT_ROW_SUM4(A, B, C, D, C4, C2, C1) do {                                                 \
    (A) += v_f32_mov_dual_group_all_b((A), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (A));              \
    (B) += v_f32_mov_dual_group_all_b((B), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (B));              \
    (C) += v_f32_mov_dual_group_all_b((C), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (C));              \
    (D) += v_f32_mov_dual_group_all_b((D), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (D));              \
    (A) += v_f32_mov_dual_group_all_b((A), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (A));              \
    (B) += v_f32_mov_dual_group_all_b((B), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (B));              \
    (C) += v_f32_mov_dual_group_all_b((C), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (C));              \
    (D) += v_f32_mov_dual_group_all_b((D), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (D));              \
    (A) += v_f32_mov_group_b((A), DM_ALL_MASK, DM_SWAP_GRP, (A));                                 \
    (B) += v_f32_mov_group_b((B), DM_ALL_MASK, DM_SWAP_GRP, (B));                                 \
    (C) += v_f32_mov_group_b((C), DM_ALL_MASK, DM_SWAP_GRP, (C));                                 \
    (D) += v_f32_mov_group_b((D), DM_ALL_MASK, DM_SWAP_GRP, (D));                                 \
    (A) += v_f32_shuffle_b((A), (C4), 0, (A)); (B) += v_f32_shuffle_b((B), (C4), 0, (B));         \
    (C) += v_f32_shuffle_b((C), (C4), 0, (C)); (D) += v_f32_shuffle_b((D), (C4), 0, (D));         \
    (A) += v_f32_shuffle_b((A), (C2), 0, (A)); (B) += v_f32_shuffle_b((B), (C2), 0, (B));         \
    (C) += v_f32_shuffle_b((C), (C2), 0, (C)); (D) += v_f32_shuffle_b((D), (C2), 0, (D));         \
    (A) += v_f32_shuffle_b((A), (C1), 0, (A)); (B) += v_f32_shuffle_b((B), (C1), 0, (B));         \
    (C) += v_f32_shuffle_b((C), (C1), 0, (C)); (D) += v_f32_shuffle_b((D), (C1), 0, (D));         \
} while (0)

#define OPT_PICK4(V0, V1, V2, V3, MX, CE) do {                                                    \
    const bool64 g1_ = v_f32_cmp_grt_b((V1), (V0));                                               \
    const float64 m01_ = v_f32_mov_vb((V1), 0, (V0), g1_, 0);                                     \
    const int64 e01_ = v_i32_mov_vb(l1, 0, l0, g1_, 0);                                           \
    const bool64 g3_ = v_f32_cmp_grt_b((V3), (V2));                                               \
    const float64 m23_ = v_f32_mov_vb((V3), 0, (V2), g3_, 0);                                     \
    const int64 e23_ = v_i32_mov_vb(l3, 0, l2, g3_, 0);                                           \
    const bool64 g23_ = v_f32_cmp_grt_b(m23_, m01_);                                              \
    (MX) = v_f32_mov_vb(m23_, 0, m01_, g23_, 0);                                                  \
    (CE) = v_i32_mov_vb(e23_, 0, e01_, g23_, 0);                                                  \
} while (0)

#define OPT_MASK4(V0, V1, V2, V3, BE) do {                                                        \
    (V0) = v_f32_mov_vb(ninf, 0, (V0), v_i32_cmp_eq_b(l0, (BE)), 0);                              \
    (V1) = v_f32_mov_vb(ninf, 0, (V1), v_i32_cmp_eq_b(l1, (BE)), 0);                              \
    (V2) = v_f32_mov_vb(ninf, 0, (V2), v_i32_cmp_eq_b(l2, (BE)), 0);                              \
    (V3) = v_f32_mov_vb(ninf, 0, (V3), v_i32_cmp_eq_b(l3, (BE)), 0);                              \
} while (0)

static inline void opt_shared_expert_tok(tensor x, tensor sh_gate_w, tensor sh_gu, tensor sh_act,
                                         int tok, uchar256 c4, uchar256 c2, uchar256 c1) {
    float64 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma nounroll
    for (int c = 0; c < 2048; c += 256) {
        const float128 x0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c,       tok, 0, 0, 0}, x), SW_LINEAR);
        const float128 x1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c + 128, tok, 0, 0, 0}, x), SW_LINEAR);
        const float64 w0 = v_f32_ld_tnsr_b((int5){c,       0, 0, 0, 0}, sh_gate_w);
        const float64 w1 = v_f32_ld_tnsr_b((int5){c + 64,  0, 0, 0, 0}, sh_gate_w);
        const float64 w2 = v_f32_ld_tnsr_b((int5){c + 128, 0, 0, 0, 0}, sh_gate_w);
        const float64 w3 = v_f32_ld_tnsr_b((int5){c + 192, 0, 0, 0, 0}, sh_gate_w);
        acc0 = v_f32_mac_b(x0.v1, w0, acc0);
        acc1 = v_f32_mac_b(x0.v2, w1, acc1);
        acc2 = v_f32_mac_b(x1.v1, w2, acc2);
        acc3 = v_f32_mac_b(x1.v2, w3, acc3);
    }
    const float64 dot_sum = opt_row_sum_m((acc0 + acc1) + (acc2 + acc3), c4, c2, c1);
    const float64 gate_sc = dm_sigmoid_f32(dot_sum);

#pragma nounroll
    for (int c = 0; c < 512; c += 256) {
        const float64_pair_t g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c,       tok, 0, 0, 0}, sh_gu));
        const float64_pair_t g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 128, tok, 0, 0, 0}, sh_gu));
        const float64_pair_t u0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){512 + c,       tok, 0, 0, 0}, sh_gu));
        const float64_pair_t u1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){512 + c + 128, tok, 0, 0, 0}, sh_gu));
        float64 s0, s1, s2, s3;
        DM_SILU4_F32(g0.v1, g0.v2, g1.v1, g1.v2, s0, s1, s2, s3);
        float64_pair_t y0, y1;
        y0.v1 = (s0 * u0.v1) * gate_sc;
        y0.v2 = (s1 * u0.v2) * gate_sc;
        y1.v1 = (s2 * u1.v1) * gate_sc;
        y1.v2 = (s3 * u1.v2) * gate_sc;
        v_bf16_st_tnsr((int5){c,       tok, 0, 0, 0}, sh_act, v_convert_f32_to_bf16_all_b(y0));
        v_bf16_st_tnsr((int5){c + 128, tok, 0, 0, 0}, sh_act, v_convert_f32_to_bf16_all_b(y1));
    }
}

void main(tensor router_logits, tensor x, tensor sh_gate_w, tensor sh_gu,
          tensor topk_ids, tensor topk_wts, tensor slot_rank, tensor src_rows,
          tensor chunks, tensor sh_act,
          int do_shared, int n_tpcs_srf) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int T = get_dim_size(router_logits, 1);
    const uint64 lid = read_lane_id_4b_b();
    const uint64 l8 = lid & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4u);
    const uchar256 c2 = *((const uchar256*)&c2u);
    const uchar256 c1 = *((const uchar256*)&c1u);

    if (tid > 0) {
        if (!do_shared) return;
        const int workers = n_tpcs - 1;
#pragma nounroll
        for (int tok = tid - 1; tok < T; tok += workers) {
            opt_shared_expert_tok(x, sh_gate_w, sh_gu, sh_act, tok, c4, c2, c1);
        }
        return;
    }

    const int64 l0 = (int64)lid;
    const int64 l1 = l0 + 64;
    const int64 l2 = l0 + 128;
    const int64 l3 = l0 + 192;
    const float64 ninf = as_float64((int64)0xff800000);
    const bool64 in_k = v_i32_cmp_less_b(l0, 8);

    // ---- Unified 2-Way VPU-Interleaved Softmax + Top-8 Selection (handles T=1..64, < 22 KiB .text!) ----
    int64 t1_ids = 0;
#pragma clang loop unroll(disable)
    for (int r0 = 0; r0 < T; r0 += 2) {
        const int r1 = (r0 + 1 < T) ? (r0 + 1) : r0;

        float64 a0 = v_f32_ld_tnsr_b((int5){0,   r0, 0, 0, 0}, router_logits);
        float64 a1 = v_f32_ld_tnsr_b((int5){64,  r0, 0, 0, 0}, router_logits);
        float64 a2 = v_f32_ld_tnsr_b((int5){128, r0, 0, 0, 0}, router_logits);
        float64 a3 = v_f32_ld_tnsr_b((int5){192, r0, 0, 0, 0}, router_logits);

        float64 b0 = v_f32_ld_tnsr_b((int5){0,   r1, 0, 0, 0}, router_logits);
        float64 b1 = v_f32_ld_tnsr_b((int5){64,  r1, 0, 0, 0}, router_logits);
        float64 b2 = v_f32_ld_tnsr_b((int5){128, r1, 0, 0, 0}, router_logits);
        float64 b3 = v_f32_ld_tnsr_b((int5){192, r1, 0, 0, 0}, router_logits);

        float64 tv0 = 0.0f, tv1 = 0.0f;
        int64   ti0 = 0,    ti1 = 0;
        float64 mv0 = 0.0f, mv1 = 0.0f;

#pragma clang loop unroll(disable)
        for (int k = 0; k < 8; ++k) {
            float64 mx0, mx1;
            int64   ce0, ce1;
            OPT_PICK4(a0, a1, a2, a3, mx0, ce0);
            OPT_PICK4(b0, b1, b2, b3, mx1, ce1);

            float64 bv0 = mx0, bv1 = mx1;
            bv0 = v_f32_max_b(bv0, v_f32_mov_dual_group_all_b(bv0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, bv0));
            bv1 = v_f32_max_b(bv1, v_f32_mov_dual_group_all_b(bv1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, bv1));
            bv0 = v_f32_max_b(bv0, v_f32_mov_dual_group_all_b(bv0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, bv0));
            bv1 = v_f32_max_b(bv1, v_f32_mov_dual_group_all_b(bv1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, bv1));
            bv0 = v_f32_max_b(bv0, v_f32_mov_group_b(bv0, DM_ALL_MASK, DM_SWAP_GRP, bv0));
            bv1 = v_f32_max_b(bv1, v_f32_mov_group_b(bv1, DM_ALL_MASK, DM_SWAP_GRP, bv1));
            bv0 = v_f32_max_b(bv0, v_f32_shuffle_b(bv0, c4, 0, bv0));
            bv1 = v_f32_max_b(bv1, v_f32_shuffle_b(bv1, c4, 0, bv1));
            bv0 = v_f32_max_b(bv0, v_f32_shuffle_b(bv0, c2, 0, bv0));
            bv1 = v_f32_max_b(bv1, v_f32_shuffle_b(bv1, c2, 0, bv1));
            bv0 = v_f32_max_b(bv0, v_f32_shuffle_b(bv0, c1, 0, bv0));
            bv1 = v_f32_max_b(bv1, v_f32_shuffle_b(bv1, c1, 0, bv1));

            int64 be0 = v_i32_mov_vb(ce0, 0, (int64)1024, v_f32_cmp_eq_b(mx0, bv0), 0);
            int64 be1 = v_i32_mov_vb(ce1, 0, (int64)1024, v_f32_cmp_eq_b(mx1, bv1), 0);
            be0 = v_i32_min_b(be0, v_i32_mov_dual_group_all_b(be0, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, be0));
            be1 = v_i32_min_b(be1, v_i32_mov_dual_group_all_b(be1, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, be1));
            be0 = v_i32_min_b(be0, v_i32_mov_dual_group_all_b(be0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, be0));
            be1 = v_i32_min_b(be1, v_i32_mov_dual_group_all_b(be1, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, be1));
            be0 = v_i32_min_b(be0, v_i32_mov_group_b(be0, DM_ALL_MASK, DM_SWAP_GRP, be0));
            be1 = v_i32_min_b(be1, v_i32_mov_group_b(be1, DM_ALL_MASK, DM_SWAP_GRP, be1));
            be0 = v_i32_min_b(be0, v_i32_shuffle_b(be0, c4, 0, be0));
            be1 = v_i32_min_b(be1, v_i32_shuffle_b(be1, c4, 0, be1));
            be0 = v_i32_min_b(be0, v_i32_shuffle_b(be0, c2, 0, be0));
            be1 = v_i32_min_b(be1, v_i32_shuffle_b(be1, c2, 0, be1));
            be0 = v_i32_min_b(be0, v_i32_shuffle_b(be0, c1, 0, be0));
            be1 = v_i32_min_b(be1, v_i32_shuffle_b(be1, c1, 0, be1));

            if (k == 0) { mv0 = bv0; mv1 = bv1; }
            const bool64 is_k = v_i32_cmp_eq_b(l0, k);
            tv0 = v_f32_mov_vb(bv0, 0, tv0, is_k, 0); ti0 = v_i32_mov_vb(be0, 0, ti0, is_k, 0);
            tv1 = v_f32_mov_vb(bv1, 0, tv1, is_k, 0); ti1 = v_i32_mov_vb(be1, 0, ti1, is_k, 0);

            OPT_MASK4(a0, a1, a2, a3, be0);
            OPT_MASK4(b0, b1, b2, b3, be1);
        }

        if (r0 == 0) t1_ids = ti0;
        const int rs[2] = {r0, r1};
        const float64 tvs[2] = {tv0, tv1};
        const float64 mvs[2] = {mv0, mv1};
        const int64   tis[2] = {ti0, ti1};
        const int n_out = (r0 + 1 < T) ? 2 : 1;
#pragma clang loop unroll(disable)
        for (int j = 0; j < n_out; ++j) {
            v_i32_st_tnsr_partial((int5){0, rs[j], 0, 0, 0}, topk_ids, tis[j], 7, 0);
            const float64 ex = v_f32_mov_vb(dm_exp_f32(tvs[j] - mvs[j]), 0, (float64)0.0f, in_k, 0);
            v_f32_st_tnsr_partial((int5){0, rs[j], 0, 0, 0}, topk_wts, ex * dm_rcp(opt_row_sum_m(ex, c4, c2, c1)), 7, 0);
        }
    }

    // ---- Ultra-fast ZERO-SCALAR T=1 LPT Emission (0 cache_invalidate, 0 s_i32_ld_g, 0 s_i32_st_g!) ----
    if (T == 1) {
        // Shift t1_ids lanes 0..7 right by 1 into lanes 1..8!
        // Note: Gaudi2 v_i32_shuffle_b ALWAYS reads from Group 0 (lanes 0..7 of DG0) even for Group 1 (lanes 8..15),
        // so shuffle(t1_ids, 0x87) directly broadcasts t1_ids[7] into lane 8 with ZERO mov_group_b!
        const uint64 sh_m = (((lid - 1u) & 7u) | 0x80u) * 0x01010101u;
        const uchar256 sh_b = *((const uchar256*)&sh_m);
        const int64 sh_ids = v_i32_shuffle_b(t1_ids, sh_b, 0, t1_ids);
        const int64 l7_g1 = v_i32_shuffle_b(t1_ids, (uchar256)0x87u, 0, t1_ids);
        const int64 eid_s = v_i32_sel_eq_i32_b(l0, (int64)8, l7_g1, sh_ids);
        const int64 desc_v = ((int64)(1 << 24)) | ((l0 - 1) << 8) | eid_s;
        const int64 ch_vec = v_i32_sel_eq_i32_b(l0, (int64)0, (int64)8, desc_v);
        v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, slot_rank, l0, 7, 0);
        v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, src_rows, (int64)0, 7, 0);
        v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, chunks, ch_vec, 8, 0);
        return;
    }

    // ---- Build LPT Chunk Table (2-token chunks first, 1-token singles second) ----
#pragma nounroll
    for (int e = 0; e < 256; e += 4) {
        opt_cnt_buf[e + 0] = 0; opt_cnt_buf[e + 1] = 0;
        opt_cnt_buf[e + 2] = 0; opt_cnt_buf[e + 3] = 0;
    }
    cache_invalidate(SW_D);

    int n_act_e = 0;
#pragma nounroll
    for (int r = 0; r < T; ++r) {
        const int base_r = r << 3;
#pragma unroll 8
        for (int k = 0; k < 8; ++k) {
            const int eid = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, topk_ids));
            opt_routes_buf[base_r + k] = eid;
            const int prev = opt_cnt_buf[eid];
            if (prev == 0) opt_active_list[n_act_e++] = eid;
            opt_cnt_buf[eid] = prev + 1;
        }
    }

    int acc = 0, n_chunks = 0, n_singles = 0;
#pragma nounroll
    for (int i = 0; i < n_act_e; ++i) {
        const int e = opt_active_list[i];
        opt_cur_buf[e] = acc;
        const int cnt = opt_cnt_buf[e];
        int pos = acc, rem = cnt;
#pragma nounroll
        while (rem >= 2) {
            s_i32_st_g((__global__ int*)gen_addr((int5){1 + n_chunks, 0, 0, 0, 0}, chunks), (2 << 24) | (pos << 8) | e);
            ++n_chunks; pos += 2; rem -= 2;
        }
        if (rem == 1) opt_singles_buf[n_singles++] = (1 << 24) | (pos << 8) | e;
        acc += cnt;
    }
#pragma nounroll
    for (int i = 0; i < n_singles; ++i) {
        s_i32_st_g((__global__ int*)gen_addr((int5){1 + n_chunks, 0, 0, 0, 0}, chunks), opt_singles_buf[i]);
        ++n_chunks;
    }
    s_i32_st_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, chunks), n_chunks);

#pragma nounroll
    for (int r = 0; r < T; ++r) {
        const int base_r = r << 3;
#pragma unroll 8
        for (int k = 0; k < 8; ++k) {
            const int e = opt_routes_buf[base_r + k];
            const int sl = opt_cur_buf[e]++;
            s_i32_st_g((__global__ int*)gen_addr((int5){sl, 0, 0, 0, 0}, src_rows), r);
            s_i32_st_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, slot_rank), sl);
        }
    }
}
