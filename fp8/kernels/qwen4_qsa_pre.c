// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B-FP8 QSA Pre-Attention (< 20 KiB L1I-resident, LUT-free):
//     - Optional FP8 de-scale (sx * sw_lin) on packed qkvg [Q(4096) | K(512) | V(512) | Gate(4096)]
//     - Per-head GemmaRMSNorm (pre-folded 1+w, D=256) + Partial NeoX RoPE-64 (dims 0..63; 64..255 untouched)
//     - Q output to [256, 8, T, 2] (KV-head-grouped for MME/FlashGQA) or [256, 16, T]
//     - K/V scatter into contiguous per-KV-head caches [256, kv_cap, 2]
//     - Indexer Q_idx GemmaRMSNorm (D=128) + Partial NeoX RoPE-64 -> [128, 4, T]
//     - Indexer K_raw scatter -> raw_k_cache [128, raw_cap] + race-free 4-token block pooling at (pos & 3) == 3
//       with GemmaRMSNorm (idx_k_norm) + Partial NeoX RoPE-64 at first block pos (4*b) -> comp_k_cache [128, comp_cap]
//
// Tensors (16 <= 16 TPC limit, dim 0 fastest):
//   0  qkvg         BF16 [9216, T]
//   1  q_norm       F32  [256]            pre-folded (1 + w), linear
//   2  k_norm       F32  [256]            pre-folded (1 + w), linear
//   3  cos_sin_tab  F32  [64, max_pos]    [0..31]=cos, [32..63]=sin
//   4  positions    I32  [T]              logical token positions (<0 skips row)
//   5  q_out        BF16 [256, 8, T, 2]   (if flags&1) or [256, 16, T]
//   6  k_cache      BF16 [256, kv_cap, 2]
//   7  v_cache      BF16 [256, kv_cap, 2]
//   8  idx_qk       BF16 [640, T]         [Q_idx(4*128=512) | K_raw(128)]
//   9  idx_q_norm   F32  [128]            pre-folded (1 + w), linear
//  10  idx_k_norm   F32  [128]            pre-folded (1 + w), linear
//  11  idx_q_out    BF16 [128, 4, T]
//  12  raw_k_cache  BF16 [128, raw_cap]
//  13  comp_k_cache BF16 [128, comp_cap]
//  14  sx           F32  [1, T]           activation scale (unread if !(flags&2))
//  15  sw_lin       F32  [9216]           linear column scales (unread if !(flags&2))
// Scalar SRFs (2):
//   S0 float eps    (1e-6f)
//   S1 int   flags  (bit 0: q_grp_major; bit 1: fold_dq; bit 2: do_idx)
// Index space: dim 1 = row r in [0..T) -> DirectPlan::add_tpc(isa, tensors, srfs, T, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

typedef struct {
    bfloat128 lo;
    bfloat128 hi;
} qsa_bf256_t;

static inline float64 qsa_ld_bf16_lin64(int5 coord, tensor t) {
    const uint64 u = v_u32_ld_tnsr_partial_b(coord, t, 63, 0, SW_UNPACK | SW_UNPCK_16_TO_32, (uint64)0);
    return as_float64(u << 16);
}

static inline qsa_bf256_t qsa_norm_rope64_d256(
    float64 x0, float64 x1, float64 x2, float64 x3,
    float64 w0, float64 w1, float64 w2, float64 w3,
    float64 cos_dup, float64 sin_signed, float eps)
{
    const float64 mx01 = v_f32_max_b(v_f32_abs_b(x0), v_f32_abs_b(x1));
    const float64 mx23 = v_f32_max_b(v_f32_abs_b(x2), v_f32_abs_b(x3));
    const float64 mx = dm_row_max(v_f32_max_b(mx01, mx23));
    const bool64 big = v_f32_cmp_grt_b(mx, 1.0e15f);
    const float64 sc = v_f32_mov_vb(dm_rcp(mx), 0, (float64)1.0f, big, 0);

    const float64 sx0 = x0 * sc;
    const float64 sx1 = x1 * sc;
    const float64 sx2 = x2 * sc;
    const float64 sx3 = x3 * sc;

    float64 sq = v_f32_mac_b(sx0, sx0, sx1 * sx1);
    sq = v_f32_mac_b(sx2, sx2, sq);
    sq = v_f32_mac_b(sx3, sx3, sq);
    const float64 sum_sq = dm_row_sum(sq);
    const float64 rrms = dm_rsqrt(sum_sq * (1.0f / 256.0f) + (eps * sc) * sc);

    // Match qwen4_ref.py: GemmaRMSNorm returns BF16, then partial NeoX RoPE-64 runs on dims [0..63].
    const float64 n0 = dm_bf16_round64((sx0 * rrms) * w0);
    const float64 n1 = (sx1 * rrms) * w1;
    const float64 n2 = (sx2 * rrms) * w2;
    const float64 n3 = (sx3 * rrms) * w3;

    const float64 n0_sw = v_f32_mov_dual_group_all_b(n0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, n0);
    const float64 r0 = n0 * cos_dup + n0_sw * sin_signed;

    qsa_bf256_t res;
    res.lo = dm_f32_pair_to_bf16_linear(r0, n1);
    res.hi = dm_f32_pair_to_bf16_linear(n2, n3);
    return res;
}

static inline bfloat128 qsa_norm_rope64_d128(
    float64 x0, float64 x1,
    float64 w0, float64 w1,
    float64 cos_dup, float64 sin_signed, float eps)
{
    const float64 mx = dm_row_max(v_f32_max_b(v_f32_abs_b(x0), v_f32_abs_b(x1)));
    const bool64 big = v_f32_cmp_grt_b(mx, 1.0e15f);
    const float64 sc = v_f32_mov_vb(dm_rcp(mx), 0, (float64)1.0f, big, 0);

    const float64 sx0 = x0 * sc;
    const float64 sx1 = x1 * sc;
    const float64 sum_sq = dm_row_sum(v_f32_mac_b(sx0, sx0, sx1 * sx1));
    const float64 rrms = dm_rsqrt(sum_sq * (1.0f / 128.0f) + (eps * sc) * sc);

    const float64 n0 = dm_bf16_round64((sx0 * rrms) * w0);
    const float64 n1 = (sx1 * rrms) * w1;

    const float64 n0_sw = v_f32_mov_dual_group_all_b(n0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, n0);
    const float64 r0 = n0 * cos_dup + n0_sw * sin_signed;
    return dm_f32_pair_to_bf16_linear(r0, n1);
}

void main(tensor qkvg, tensor q_norm, tensor k_norm, tensor cos_sin_tab, tensor positions,
          tensor q_out, tensor k_cache, tensor v_cache,
          tensor idx_qk, tensor idx_q_norm, tensor idx_k_norm,
          tensor idx_q_out, tensor raw_k_cache, tensor comp_k_cache,
          tensor sx, tensor sw_lin,
          float eps, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int q_grp_major = flags & 1;
    const int fold_dq     = (flags >> 1) & 1;
    const int do_idx      = (flags >> 2) & 1;

    const float64 qw0 = v_f32_ld_tnsr_b((int5){  0, 0, 0, 0, 0}, q_norm);
    const float64 qw1 = v_f32_ld_tnsr_b((int5){ 64, 0, 0, 0, 0}, q_norm);
    const float64 qw2 = v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, q_norm);
    const float64 qw3 = v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, q_norm);

    const float64 kw0 = v_f32_ld_tnsr_b((int5){  0, 0, 0, 0, 0}, k_norm);
    const float64 kw1 = v_f32_ld_tnsr_b((int5){ 64, 0, 0, 0, 0}, k_norm);
    const float64 kw2 = v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, k_norm);
    const float64 kw3 = v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, k_norm);

    float64 iqw0 = 0.0f, iqw1 = 0.0f, ikw0 = 0.0f, ikw1 = 0.0f;
    if (do_idx) {
        iqw0 = v_f32_ld_tnsr_b((int5){ 0, 0, 0, 0, 0}, idx_q_norm);
        iqw1 = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, idx_q_norm);
        ikw0 = v_f32_ld_tnsr_b((int5){ 0, 0, 0, 0, 0}, idx_k_norm);
        ikw1 = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, idx_k_norm);
    }

    const int max_pos  = get_dim_size(cos_sin_tab, 1);
    const int kv_cap   = get_dim_size(k_cache, 1);
    const int raw_cap  = get_dim_size(raw_k_cache, 1);
    const int comp_cap = get_dim_size(comp_k_cache, 1);

    const int64 lane_i = as_int64(read_lane_id_4b_b());
    const float64 rope_sign = v_f32_sel_less_i32_b(lane_i, (int64)32, (float64)-1.0f, (float64)1.0f);

    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pos < 0) continue;

        int pos_c = pos;
        if ((unsigned int)pos_c >= (unsigned int)max_pos) pos_c = 0;
        const float64 cs = v_f32_ld_tnsr_b((int5){0, pos_c, 0, 0, 0}, cos_sin_tab);
        const float64 cos_dup    = v_f32_mov_dual_group_all_b(cs, DM_ALL_MASK, 0, 1, 0, 1, DM_ALL_DG, cs);
        const float64 sin_signed = v_f32_mov_dual_group_all_b(cs, DM_ALL_MASK, 2, 3, 2, 3, DM_ALL_DG, cs) * rope_sign;

        float64 s_row = 1.0f;
        if (fold_dq) {
            s_row = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, sx));
        }

        // ---- 1. Single-site Q (h=0..15) + K (h=16..17) GemmaRMSNorm + Partial RoPE-64 ----
        const int kv_ok = ((unsigned int)pos < (unsigned int)kv_cap);
        const int n_qk_heads = kv_ok ? 18 : 16;
#pragma nounroll
        for (int h = 0; h < n_qk_heads; ++h) {
            const int c = h << 8;
            float64 x0 = qsa_ld_bf16_lin64((int5){c +   0, r, 0, 0, 0}, qkvg);
            float64 x1 = qsa_ld_bf16_lin64((int5){c +  64, r, 0, 0, 0}, qkvg);
            float64 x2 = qsa_ld_bf16_lin64((int5){c + 128, r, 0, 0, 0}, qkvg);
            float64 x3 = qsa_ld_bf16_lin64((int5){c + 192, r, 0, 0, 0}, qkvg);
            if (fold_dq) {
                x0 = dm_bf16_round64(x0 * (s_row * v_f32_ld_tnsr_b((int5){c +   0, 0, 0, 0, 0}, sw_lin)));
                x1 = dm_bf16_round64(x1 * (s_row * v_f32_ld_tnsr_b((int5){c +  64, 0, 0, 0, 0}, sw_lin)));
                x2 = dm_bf16_round64(x2 * (s_row * v_f32_ld_tnsr_b((int5){c + 128, 0, 0, 0, 0}, sw_lin)));
                x3 = dm_bf16_round64(x3 * (s_row * v_f32_ld_tnsr_b((int5){c + 192, 0, 0, 0, 0}, sw_lin)));
            }
            const float64 w0 = (h < 16) ? qw0 : kw0;
            const float64 w1 = (h < 16) ? qw1 : kw1;
            const float64 w2 = (h < 16) ? qw2 : kw2;
            const float64 w3 = (h < 16) ? qw3 : kw3;
            const qsa_bf256_t fin = qsa_norm_rope64_d256(x0, x1, x2, x3, w0, w1, w2, w3, cos_dup, sin_signed, eps);
            if (h < 16) {
                if (q_grp_major) {
                    v_bf16_st_tnsr((int5){  0, h & 7, r, h >> 3, 0}, q_out, fin.lo);
                    v_bf16_st_tnsr((int5){128, h & 7, r, h >> 3, 0}, q_out, fin.hi);
                } else {
                    v_bf16_st_tnsr((int5){  0, h, r, 0, 0}, q_out, fin.lo);
                    v_bf16_st_tnsr((int5){128, h, r, 0, 0}, q_out, fin.hi);
                }
            } else {
                const int kh = h - 16;
                v_bf16_st_tnsr((int5){  0, pos, kh, 0, 0}, k_cache, fin.lo);
                v_bf16_st_tnsr((int5){128, pos, kh, 0, 0}, k_cache, fin.hi);
            }
        }

        // ---- 2. V scatter (2 KV heads x D=256) + optional in-place Gate [5120..9215] FP8 de-scale ----
        if (kv_ok) {
#pragma nounroll
            for (int kh = 0; kh < 2; ++kh) {
                const int cv = 4608 + (kh << 8);
                if (fold_dq) {
                    const float64 v0 = qsa_ld_bf16_lin64((int5){cv +   0, r, 0, 0, 0}, qkvg) * (s_row * v_f32_ld_tnsr_b((int5){cv +   0, 0, 0, 0, 0}, sw_lin));
                    const float64 v1 = qsa_ld_bf16_lin64((int5){cv +  64, r, 0, 0, 0}, qkvg) * (s_row * v_f32_ld_tnsr_b((int5){cv +  64, 0, 0, 0, 0}, sw_lin));
                    const float64 v2 = qsa_ld_bf16_lin64((int5){cv + 128, r, 0, 0, 0}, qkvg) * (s_row * v_f32_ld_tnsr_b((int5){cv + 128, 0, 0, 0, 0}, sw_lin));
                    const float64 v3 = qsa_ld_bf16_lin64((int5){cv + 192, r, 0, 0, 0}, qkvg) * (s_row * v_f32_ld_tnsr_b((int5){cv + 192, 0, 0, 0, 0}, sw_lin));
                    v_bf16_st_tnsr((int5){  0, pos, kh, 0, 0}, v_cache, dm_f32_pair_to_bf16_linear(v0, v1));
                    v_bf16_st_tnsr((int5){128, pos, kh, 0, 0}, v_cache, dm_f32_pair_to_bf16_linear(v2, v3));
                } else {
                    const bfloat128 v_lo = v_bf16_ld_tnsr_b((int5){cv +   0, r, 0, 0, 0}, qkvg);
                    const bfloat128 v_hi = v_bf16_ld_tnsr_b((int5){cv + 128, r, 0, 0, 0}, qkvg);
                    v_bf16_st_tnsr((int5){  0, pos, kh, 0, 0}, v_cache, v_lo);
                    v_bf16_st_tnsr((int5){128, pos, kh, 0, 0}, v_cache, v_hi);
                }
            }
        }
        if (fold_dq) {
#pragma nounroll
            for (int cg = 5120; cg < 9216; cg += 128) {
                const float64 g0 = qsa_ld_bf16_lin64((int5){cg,      r, 0, 0, 0}, qkvg) * (s_row * v_f32_ld_tnsr_b((int5){cg,      0, 0, 0, 0}, sw_lin));
                const float64 g1 = qsa_ld_bf16_lin64((int5){cg + 64, r, 0, 0, 0}, qkvg) * (s_row * v_f32_ld_tnsr_b((int5){cg + 64, 0, 0, 0, 0}, sw_lin));
                v_bf16_st_tnsr((int5){cg, r, 0, 0, 0}, qkvg, dm_f32_pair_to_bf16_linear(g0, g1));
            }
        }

        // ---- 3. Single-site Indexer Q_idx (ih=0..3) + K_comp (ih=4 on block completion) ----
        if (do_idx) {
            const bfloat128 kraw_bf = v_bf16_ld_tnsr_b((int5){512, r, 0, 0, 0}, idx_qk);
            if ((unsigned int)pos < (unsigned int)raw_cap) {
                v_bf16_st_tnsr((int5){0, pos, 0, 0, 0}, raw_k_cache, kraw_bf);
            }
            const int blk = pos >> 2;
            const int do_comp = ((pos & 3) == 3) && ((unsigned int)blk < (unsigned int)comp_cap);
            const int n_ih = do_comp ? 5 : 4;
#pragma nounroll
            for (int ih = 0; ih < n_ih; ++ih) {
                float64 ix0, ix1, iw0, iw1, c_use, s_use;
                if (ih < 4) {
                    const int ci = ih << 7;
                    ix0 = qsa_ld_bf16_lin64((int5){ci,      r, 0, 0, 0}, idx_qk);
                    ix1 = qsa_ld_bf16_lin64((int5){ci + 64, r, 0, 0, 0}, idx_qk);
                    iw0 = iqw0; iw1 = iqw1;
                    c_use = cos_dup; s_use = sin_signed;
                } else {
                    float64 sum_lo = qsa_ld_bf16_lin64((int5){512, r, 0, 0, 0}, idx_qk);
                    float64 sum_hi = qsa_ld_bf16_lin64((int5){576, r, 0, 0, 0}, idx_qk);
#pragma nounroll
                    for (int j = 1; j <= 3; ++j) {
                        const int p_prev = pos - j;
                        float64 pj_lo, pj_hi;
                        if (r >= j && s_i32_ld_g((__global__ int*)gen_addr((int5){r - j, 0, 0, 0, 0}, positions)) == p_prev) {
                            pj_lo = qsa_ld_bf16_lin64((int5){512, r - j, 0, 0, 0}, idx_qk);
                            pj_hi = qsa_ld_bf16_lin64((int5){576, r - j, 0, 0, 0}, idx_qk);
                        } else {
                            pj_lo = qsa_ld_bf16_lin64((int5){ 0, p_prev, 0, 0, 0}, raw_k_cache);
                            pj_hi = qsa_ld_bf16_lin64((int5){64, p_prev, 0, 0, 0}, raw_k_cache);
                        }
                        sum_lo += pj_lo;
                        sum_hi += pj_hi;
                    }
                    ix0 = dm_bf16_round64(sum_lo * 0.25f);
                    ix1 = dm_bf16_round64(sum_hi * 0.25f);
                    iw0 = ikw0; iw1 = ikw1;
                    int p_first = pos - 3;
                    if ((unsigned int)p_first >= (unsigned int)max_pos) p_first = 0;
                    const float64 cs_k = v_f32_ld_tnsr_b((int5){0, p_first, 0, 0, 0}, cos_sin_tab);
                    c_use = v_f32_mov_dual_group_all_b(cs_k, DM_ALL_MASK, 0, 1, 0, 1, DM_ALL_DG, cs_k);
                    s_use = v_f32_mov_dual_group_all_b(cs_k, DM_ALL_MASK, 2, 3, 2, 3, DM_ALL_DG, cs_k) * rope_sign;
                }
                const bfloat128 ifin = qsa_norm_rope64_d128(ix0, ix1, iw0, iw1, c_use, s_use, eps);
                if (ih < 4) {
                    v_bf16_st_tnsr((int5){0, ih, r, 0, 0}, idx_q_out, ifin);
                } else {
                    v_bf16_st_tnsr((int5){0, blk, 0, 0, 0}, comp_k_cache, ifin);
                }
            }
        }
    }
}
