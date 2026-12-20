// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Decode/Verify Router + LPT Expert Chunking + Fused Shared-Expert Pre-Gated SwiGLU.
//
// Core 0 (tid == 0):
//   - Exact FP32 softmax + top-8 selection (lowest-index tie-breaking) + renormalization on router_logits [256, T]
//   - Writes topk_ids [8, T], topk_wts [8, T]
//   - Builds zero-host-roundtrip LPT chunk table (2-token chunks first, 1-token chunks second) into:
//     chunks [S + 1] (chunks[0] = n_chunks; chunks[1+c] = (count << 24) | (begin << 8) | expert_id),
//     src_rows [S]   (slot -> tok_idx),
//     slot_rank [8, T] ((k, tok) -> slot).
//   Supports T = 1..64 (S = T * 8 <= 512).
//
// Cores 1..n_tpcs-1 (tid >= 1, when do_shared != 0):
//   - Simultaneously compute sh_gate_scalar = sigmoid(dot(x[t], sh_gate_w))
//   - Compute pre-gated sh_act [512, T] = bf16(sh_gate_scalar * SiLU(sh_gu[:512, t]) * sh_gu[512:, t])
//     so sh_w2 MME directly produces final sh_out without a post-multiply!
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

__local__ int q4_cnt_buf[256];
__local__ int q4_cur_buf[256];
__local__ int q4_active_list[256];
__local__ int q4_routes_buf[512];
__local__ int q4_singles_buf[512];

static inline float64 q4_row_max_m(float64 v, uchar256 c4, uchar256 c2, uchar256 c1) {
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, c4, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, c2, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, c1, 0, v));
    return v;
}

static inline float64 q4_row_sum_m(float64 v, uchar256 c4, uchar256 c2, uchar256 c1) {
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v);
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v);
    v += v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    v += v_f32_shuffle_b(v, c4, 0, v);
    v += v_f32_shuffle_b(v, c2, 0, v);
    v += v_f32_shuffle_b(v, c1, 0, v);
    return v;
}

static inline int64 q4_row_min_i32_m(int64 v, uchar256 c4, uchar256 c2, uchar256 c1) {
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v));
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v));
    v = v_i32_min_b(v, v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, c4, 0, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, c2, 0, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, c1, 0, v));
    return v;
}

static inline void q4_shared_expert_tok(tensor x, tensor sh_gate_w, tensor sh_gu, tensor sh_act,
                                        int tok, uchar256 c4, uchar256 c2, uchar256 c1) {
    // 1. sh_gate_scalar = sigmoid(dot(x[0..2047, tok], sh_gate_w[0..2047]))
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
    const float64 dot_sum = q4_row_sum_m((acc0 + acc1) + (acc2 + acc3), c4, c2, c1);
    const float64 gate_sc = dm_sigmoid_f32(dot_sum);

    // 2. sh_act[0..511, tok] = bf16(gate_sc * SiLU(sh_gu[0..511, tok]) * sh_gu[512..1023, tok])
    //    Interleaved 1-op BF16<->F32 (zero shuffles!).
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

    // ---- Cores 1..n_tpcs-1: Shared Expert Gate + SwiGLU in parallel with Core 0! ----
    if (tid > 0) {
        if (!do_shared) return;
        const int workers = n_tpcs - 1;
#pragma nounroll
        for (int tok = tid - 1; tok < T; tok += workers) {
            q4_shared_expert_tok(x, sh_gate_w, sh_gu, sh_act, tok, c4, c2, c1);
        }
        return;
    }

    // ---- Core 0: Exact FP32 Softmax + Top-8 + Renorm + Compact LPT Chunk Table ----
    const int64 l0 = (int64)lid;
    const int64 l1 = l0 + 64;
    const int64 l2 = l0 + 128;
    const int64 l3 = l0 + 192;
    const float64 ninf = as_float64((int64)0xff800000);
    const bool64 in_k = v_i32_cmp_less_b(l0, 8);

#pragma nounroll
    for (int r = 0; r < T; ++r) {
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

            const float64 best_v = q4_row_max_m(mx, c4, c2, c1);
            const bool64 eq = v_f32_cmp_eq_b(mx, best_v);
            const int64 best_e = q4_row_min_i32_m(v_i32_mov_vb(col_e, 0, (int64)1024, eq, 0), c4, c2, c1);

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
        const float64 wts = ex * dm_rcp(q4_row_sum_m(ex, c4, c2, c1));
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, topk_wts, wts, 7, 0);
    }

#pragma nounroll
    for (int e = 0; e < 256; e += 4) {
        q4_cnt_buf[e + 0] = 0;
        q4_cnt_buf[e + 1] = 0;
        q4_cnt_buf[e + 2] = 0;
        q4_cnt_buf[e + 3] = 0;
    }
    cache_invalidate(SW_D);

    int n_act_e = 0;
#pragma nounroll
    for (int r = 0; r < T; ++r) {
#pragma nounroll
        for (int k = 0; k < 8; ++k) {
            const int eid = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, topk_ids));
            q4_routes_buf[r * 8 + k] = eid;
            if (q4_cnt_buf[eid] == 0) q4_active_list[n_act_e++] = eid;
            q4_cnt_buf[eid] += 1;
        }
    }

    // Build LPT chunk table: 2-token chunks first (2x weight reuse), 1-token singles second.
    int acc = 0;
    int n_chunks = 0;
    int n_singles = 0;
#pragma nounroll
    for (int i = 0; i < n_act_e; ++i) {
        const int e = q4_active_list[i];
        q4_cur_buf[e] = acc;
        const int cnt = q4_cnt_buf[e];
        int pos = acc;
        int rem = cnt;
#pragma nounroll
        while (rem >= 2) {
            s_i32_st_g((__global__ int*)gen_addr((int5){1 + n_chunks, 0, 0, 0, 0}, chunks),
                       (2 << 24) | (pos << 8) | e);
            ++n_chunks;
            pos += 2;
            rem -= 2;
        }
        if (rem == 1) {
            q4_singles_buf[n_singles++] = (1 << 24) | (pos << 8) | e;
        }
        acc += cnt;
    }
#pragma nounroll
    for (int i = 0; i < n_singles; ++i) {
        s_i32_st_g((__global__ int*)gen_addr((int5){1 + n_chunks, 0, 0, 0, 0}, chunks), q4_singles_buf[i]);
        ++n_chunks;
    }
    s_i32_st_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, chunks), n_chunks);

    // Emit src_rows[slot] = tok and slot_rank[k, tok] = slot
#pragma nounroll
    for (int r = 0; r < T; ++r) {
#pragma nounroll
        for (int k = 0; k < 8; ++k) {
            const int e = q4_routes_buf[r * 8 + k];
            const int sl = q4_cur_buf[e]++;
            s_i32_st_g((__global__ int*)gen_addr((int5){sl, 0, 0, 0, 0}, src_rows), r);
            s_i32_st_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, slot_rank), sl);
        }
    }
}
