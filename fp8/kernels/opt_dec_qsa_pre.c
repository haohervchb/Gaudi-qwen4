// SPDX-License-Identifier: Apache-2.0
// Phase 6C Custom Fused Kernel: Head-Parallel 24-TPC QSA Pre-Attention (`24 * T` work items -> 100% TPC utilization @ T=1!)
//
// Baseline qwen4_qsa_pre.c split ONLY by T (1 core at T=1 doing 18 Q/K + 2 V + 4 idx + 4096 gate = 8.2-9.7 us!).
// This kernel splits each token into 24 independent work items (`item = r * 24 + h`):
//   h =  0..15 : Q head h (D=256: optional FP8 dq + GemmaRMSNorm + RoPE-64 -> q_grp)
//   h = 16..17 : K head kh (D=256: dq + norm + RoPE-64 -> k_cache) + V head kh (D=256: dq -> v_cache)
//   h = 18..21 : Gate FP8 descale slice `(h-18)*1024 .. +1024` (instant no-op when fold_dq == 0!)
//   h = 22..23 : Indexer Q_idx + raw_k_cache + comp_k_cache (when do_idx == 1; skip if overlapped!)
//
// Tensors (16 <= 16 TPC limit, identical contract to qwen4_qsa_pre.c!):
//   0  qkvg, 1 q_norm, 2 k_norm, 3 cos_sin_tab, 4 positions, 5 q_out, 6 k_cache, 7 v_cache,
//   8  idx_qk, 9 idx_q_norm, 10 idx_k_norm, 11 idx_q_out, 12 raw_k_cache, 13 comp_k_cache, 14 sx, 15 sw_lin
// SRFs (2): S0 float eps, S1 int flags (bit 0: q_grp_major; bit 1: fold_dq; bit 2: do_idx)
// Index space: dim 1 = item in [0 .. 24 * T) -> DirectPlan::add_tpc(..., 24 * T, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

typedef struct { bfloat128 lo; bfloat128 hi; } oqp_bf256_t;

static inline float64 oqp_ld_bf16_lin64(int5 coord, tensor t) {
    const uint64 u = v_u32_ld_tnsr_partial_b(coord, t, 63, 0, SW_UNPACK | SW_UNPCK_16_TO_32, (uint64)0);
    return as_float64(u << 16);
}

static inline oqp_bf256_t oqp_norm_rope64_d256(
    float64 x0, float64 x1, float64 x2, float64 x3,
    float64 w0, float64 w1, float64 w2, float64 w3,
    float64 cos_dup, float64 sin_signed, float eps)
{
    const float64 mx = dm_row_max(v_f32_max_b(
        v_f32_max_b(v_f32_abs_b(x0), v_f32_abs_b(x1)),
        v_f32_max_b(v_f32_abs_b(x2), v_f32_abs_b(x3))));
    const bool64 big = v_f32_cmp_grt_b(mx, 1.0e15f);
    const float64 sc = v_f32_mov_vb(dm_rcp(mx), 0, (float64)1.0f, big, 0);
    const float64 sx0 = x0 * sc, sx1 = x1 * sc, sx2 = x2 * sc, sx3 = x3 * sc;
    float64 sq = v_f32_mac_b(sx0, sx0, sx1 * sx1);
    sq = v_f32_mac_b(sx2, sx2, sq);
    sq = v_f32_mac_b(sx3, sx3, sq);
    const float64 rrms = dm_rsqrt(dm_row_sum(sq) * (1.0f / 256.0f) + (eps * sc) * sc);
    const float64 n0 = dm_bf16_round64((sx0 * rrms) * w0);
    const float64 n1 = (sx1 * rrms) * w1;
    const float64 n2 = (sx2 * rrms) * w2;
    const float64 n3 = (sx3 * rrms) * w3;
    const float64 n0_sw = v_f32_mov_dual_group_all_b(n0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, n0);
    const float64 r0 = n0 * cos_dup + n0_sw * sin_signed;
    oqp_bf256_t res = { dm_f32_pair_to_bf16_linear(r0, n1), dm_f32_pair_to_bf16_linear(n2, n3) };
    return res;
}

static inline bfloat128 oqp_norm_rope64_d128(
    float64 x0, float64 x1, float64 w0, float64 w1,
    float64 cos_dup, float64 sin_signed, float eps)
{
    const float64 mx = dm_row_max(v_f32_max_b(v_f32_abs_b(x0), v_f32_abs_b(x1)));
    const bool64 big = v_f32_cmp_grt_b(mx, 1.0e15f);
    const float64 sc = v_f32_mov_vb(dm_rcp(mx), 0, (float64)1.0f, big, 0);
    const float64 sx0 = x0 * sc, sx1 = x1 * sc;
    const float64 rrms = dm_rsqrt(dm_row_sum(v_f32_mac_b(sx0, sx0, sx1 * sx1)) * (1.0f / 128.0f) + (eps * sc) * sc);
    const float64 n0 = dm_bf16_round64((sx0 * rrms) * w0);
    const float64 n1 = (sx1 * rrms) * w1;
    const float64 n0_sw = v_f32_mov_dual_group_all_b(n0, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, n0);
    return dm_f32_pair_to_bf16_linear(n0 * cos_dup + n0_sw * sin_signed, n1);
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

    const int max_pos  = get_dim_size(cos_sin_tab, 1);
    const int kv_cap   = get_dim_size(k_cache, 1);
    const int raw_cap  = get_dim_size(raw_k_cache, 1);
    const int comp_cap = get_dim_size(comp_k_cache, 1);

    const int64 lane_i = as_int64(read_lane_id_4b_b());
    const float64 rope_sign = v_f32_sel_less_i32_b(lane_i, (int64)32, (float64)-1.0f, (float64)1.0f);

#pragma nounroll
    for (int item = start[1]; item < end[1]; ++item) {
        const int r = item / 24;
        const int h = item - r * 24;

        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pos < 0) continue;

        float64 s_row = 1.0f;
        if (fold_dq && h < 22) {
            s_row = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, sx), 0);
        }

        // ---- h = 0..17: Q (0..15) and K+V (16..17) ----
        if (h < 18) {
            const int kv_ok = ((unsigned int)pos < (unsigned int)kv_cap);
            if (h >= 16 && !kv_ok) continue;

            int pos_c = pos;
            if ((unsigned int)pos_c >= (unsigned int)max_pos) pos_c = 0;
            const float64 cs = v_f32_ld_tnsr_b((int5){0, pos_c, 0, 0, 0}, cos_sin_tab);
            const float64 cos_dup    = v_f32_mov_dual_group_all_b(cs, DM_ALL_MASK, 0, 1, 0, 1, DM_ALL_DG, cs);
            const float64 sin_signed = v_f32_mov_dual_group_all_b(cs, DM_ALL_MASK, 2, 3, 2, 3, DM_ALL_DG, cs) * rope_sign;

            const int c = h << 8;
            float64 x0 = oqp_ld_bf16_lin64((int5){c +   0, r, 0, 0, 0}, qkvg);
            float64 x1 = oqp_ld_bf16_lin64((int5){c +  64, r, 0, 0, 0}, qkvg);
            float64 x2 = oqp_ld_bf16_lin64((int5){c + 128, r, 0, 0, 0}, qkvg);
            float64 x3 = oqp_ld_bf16_lin64((int5){c + 192, r, 0, 0, 0}, qkvg);
            if (fold_dq) {
                x0 = dm_bf16_round64(x0 * (s_row * v_f32_ld_tnsr_b((int5){c +   0, 0, 0, 0, 0}, sw_lin)));
                x1 = dm_bf16_round64(x1 * (s_row * v_f32_ld_tnsr_b((int5){c +  64, 0, 0, 0, 0}, sw_lin)));
                x2 = dm_bf16_round64(x2 * (s_row * v_f32_ld_tnsr_b((int5){c + 128, 0, 0, 0, 0}, sw_lin)));
                x3 = dm_bf16_round64(x3 * (s_row * v_f32_ld_tnsr_b((int5){c + 192, 0, 0, 0, 0}, sw_lin)));
            }
            const float64 w0 = v_f32_ld_tnsr_b((int5){  0, 0, 0, 0, 0}, (h < 16) ? q_norm : k_norm);
            const float64 w1 = v_f32_ld_tnsr_b((int5){ 64, 0, 0, 0, 0}, (h < 16) ? q_norm : k_norm);
            const float64 w2 = v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, (h < 16) ? q_norm : k_norm);
            const float64 w3 = v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, (h < 16) ? q_norm : k_norm);
            const oqp_bf256_t fin = oqp_norm_rope64_d256(x0, x1, x2, x3, w0, w1, w2, w3, cos_dup, sin_signed, eps);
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

                // Also scatter corresponding V head kh!
                const int cv = 4608 + (kh << 8);
                if (fold_dq) {
                    const float64 v0 = oqp_ld_bf16_lin64((int5){cv +   0, r, 0, 0, 0}, qkvg) * (s_row * v_f32_ld_tnsr_b((int5){cv +   0, 0, 0, 0, 0}, sw_lin));
                    const float64 v1 = oqp_ld_bf16_lin64((int5){cv +  64, r, 0, 0, 0}, qkvg) * (s_row * v_f32_ld_tnsr_b((int5){cv +  64, 0, 0, 0, 0}, sw_lin));
                    const float64 v2 = oqp_ld_bf16_lin64((int5){cv + 128, r, 0, 0, 0}, qkvg) * (s_row * v_f32_ld_tnsr_b((int5){cv + 128, 0, 0, 0, 0}, sw_lin));
                    const float64 v3 = oqp_ld_bf16_lin64((int5){cv + 192, r, 0, 0, 0}, qkvg) * (s_row * v_f32_ld_tnsr_b((int5){cv + 192, 0, 0, 0, 0}, sw_lin));
                    v_bf16_st_tnsr((int5){  0, pos, kh, 0, 0}, v_cache, dm_f32_pair_to_bf16_linear(v0, v1));
                    v_bf16_st_tnsr((int5){128, pos, kh, 0, 0}, v_cache, dm_f32_pair_to_bf16_linear(v2, v3));
                } else {
                    v_bf16_st_tnsr((int5){  0, pos, kh, 0, 0}, v_cache, v_bf16_ld_tnsr_b((int5){cv +   0, r, 0, 0, 0}, qkvg));
                    v_bf16_st_tnsr((int5){128, pos, kh, 0, 0}, v_cache, v_bf16_ld_tnsr_b((int5){cv + 128, r, 0, 0, 0}, qkvg));
                }
            }
            continue;
        }

        // ---- h = 18..21: Parallel Gate [5120..9215] FP8 descale (1024 cols per core!) ----
        if (h < 22) {
            if (!fold_dq) continue;
            const int cg0 = 5120 + ((h - 18) << 10);
#pragma nounroll
            for (int off = 0; off < 1024; off += 128) {
                const int cg = cg0 + off;
                const float64 g0 = oqp_ld_bf16_lin64((int5){cg,      r, 0, 0, 0}, qkvg) * (s_row * v_f32_ld_tnsr_b((int5){cg,      0, 0, 0, 0}, sw_lin));
                const float64 g1 = oqp_ld_bf16_lin64((int5){cg + 64, r, 0, 0, 0}, qkvg) * (s_row * v_f32_ld_tnsr_b((int5){cg + 64, 0, 0, 0, 0}, sw_lin));
                v_bf16_st_tnsr((int5){cg, r, 0, 0, 0}, qkvg, dm_f32_pair_to_bf16_linear(g0, g1));
            }
            continue;
        }

        // ---- h = 22..23: Indexer Q_idx + K_raw + K_comp ----
        if (!do_idx) continue;
        int pos_c = pos;
        if ((unsigned int)pos_c >= (unsigned int)max_pos) pos_c = 0;
        const float64 cs = v_f32_ld_tnsr_b((int5){0, pos_c, 0, 0, 0}, cos_sin_tab);
        const float64 cos_dup    = v_f32_mov_dual_group_all_b(cs, DM_ALL_MASK, 0, 1, 0, 1, DM_ALL_DG, cs);
        const float64 sin_signed = v_f32_mov_dual_group_all_b(cs, DM_ALL_MASK, 2, 3, 2, 3, DM_ALL_DG, cs) * rope_sign;
        const float64 iqw0 = v_f32_ld_tnsr_b((int5){ 0, 0, 0, 0, 0}, idx_q_norm);
        const float64 iqw1 = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, idx_q_norm);

        // Single-site loop over idx heads (h==22: ih=0..1; h==23: ih=2..3 [+ ih=4 comp_k]) -> < 20 KiB .text!
        const int blk = pos >> 2;
        const int do_comp = (h == 23) && ((pos & 3) == 3) && ((unsigned int)blk < (unsigned int)comp_cap);
        if (h == 23 && ((unsigned int)pos < (unsigned int)raw_cap)) {
            v_bf16_st_tnsr((int5){0, pos, 0, 0, 0}, raw_k_cache, v_bf16_ld_tnsr_b((int5){512, r, 0, 0, 0}, idx_qk));
        }
        const int ih_lo = (h == 22) ? 0 : 2;
        const int ih_hi = (h == 22) ? 2 : (do_comp ? 5 : 4);
#pragma nounroll
        for (int ih = ih_lo; ih < ih_hi; ++ih) {
            float64 ix0, ix1, iw0, iw1, c_use, s_use;
            if (ih < 4) {
                const int ci = ih << 7;
                ix0 = oqp_ld_bf16_lin64((int5){ci,      r, 0, 0, 0}, idx_qk);
                ix1 = oqp_ld_bf16_lin64((int5){ci + 64, r, 0, 0, 0}, idx_qk);
                iw0 = iqw0; iw1 = iqw1; c_use = cos_dup; s_use = sin_signed;
            } else {
                float64 sum_lo = oqp_ld_bf16_lin64((int5){512, r, 0, 0, 0}, idx_qk);
                float64 sum_hi = oqp_ld_bf16_lin64((int5){576, r, 0, 0, 0}, idx_qk);
#pragma nounroll
                for (int j = 1; j <= 3; ++j) {
                    const int p_prev = pos - j;
                    if (r >= j && s_i32_ld_g((__global__ int*)gen_addr((int5){r - j, 0, 0, 0, 0}, positions)) == p_prev) {
                        sum_lo += oqp_ld_bf16_lin64((int5){512, r - j, 0, 0, 0}, idx_qk);
                        sum_hi += oqp_ld_bf16_lin64((int5){576, r - j, 0, 0, 0}, idx_qk);
                    } else {
                        sum_lo += oqp_ld_bf16_lin64((int5){ 0, p_prev, 0, 0, 0}, raw_k_cache);
                        sum_hi += oqp_ld_bf16_lin64((int5){64, p_prev, 0, 0, 0}, raw_k_cache);
                    }
                }
                ix0 = dm_bf16_round64(sum_lo * 0.25f);
                ix1 = dm_bf16_round64(sum_hi * 0.25f);
                iw0 = v_f32_ld_tnsr_b((int5){ 0, 0, 0, 0, 0}, idx_k_norm);
                iw1 = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, idx_k_norm);
                int p_first = pos - 3;
                if ((unsigned int)p_first >= (unsigned int)max_pos) p_first = 0;
                const float64 cs_k = v_f32_ld_tnsr_b((int5){0, p_first, 0, 0, 0}, cos_sin_tab);
                c_use = v_f32_mov_dual_group_all_b(cs_k, DM_ALL_MASK, 0, 1, 0, 1, DM_ALL_DG, cs_k);
                s_use = v_f32_mov_dual_group_all_b(cs_k, DM_ALL_MASK, 2, 3, 2, 3, DM_ALL_DG, cs_k) * rope_sign;
            }
            const bfloat128 ifin = oqp_norm_rope64_d128(ix0, ix1, iw0, iw1, c_use, s_use, eps);
            if (ih < 4) v_bf16_st_tnsr((int5){0, ih, r, 0, 0}, idx_q_out, ifin);
            else        v_bf16_st_tnsr((int5){0, blk, 0, 0, 0}, comp_k_cache, ifin);
        }
    }
}
