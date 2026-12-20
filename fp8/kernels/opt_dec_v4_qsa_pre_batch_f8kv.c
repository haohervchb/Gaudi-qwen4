// SPDX-License-Identifier: Apache-2.0
// Decode V6 Single-Launch 24-TPC Multi-Slot Batched QSA Pre-Attention (FP8 KV Buddy Arena):
//   Collapses B separate per-slot `opt_dec_qsa_pre_f8kv` launches (80 launches/step @ B=8,
//   160 launches/step @ B=16) into ONE single 24-TPC launch per QSA layer (10 launches/step)
//   with ZERO ECB descriptor patching!
//
//   Uses the contiguous `kv_buddy_arena` viewed as flat 256-byte rows (`F8 [256, arena_rows]`
//   for k_cache/v_cache and `BF16 [128, arena_rows]` for raw_k_cache/comp_k_cache), indexed per
//   lane via a tiny SRAM table `lane_kv_meta (I32 [2, 16]) = {base_row, kv_cap}`!
//   100.000000% BIT-EXACT to per-slot `opt_dec_qsa_pre_f8kv.c`!
//
// Tensors (15 <= 16 TPC limit, dim 0 fastest):
//   0  qkvg          BF16 [9216, B * T_slot]
//   1  q_norm        F32  [256]
//   2  k_norm        F32  [256]
//   3  cos_sin_tab   F32  [64, max_pos]
//   4  positions     I32  [B * T_slot]
//   5  q_out         BF16 [256, 8, T_slot, 2, B]   (exact contiguous match to per-lane A.q_grp!)
//   6  kv_arena_f8   F8   [256, arena_rows]
//   7  kv_arena_bf16 BF16 [128, arena_rows]
//   8  idx_qk        BF16 [640, B * T_slot]
//   9  idx_q_norm    F32  [128]
//  10  idx_k_norm    F32  [128]
//  11  idx_q_out     BF16 [128, 4, B * T_slot]
//  12  sx            F32  [64, B * T_slot]
//  13  sw_lin        F32  [9216]
//  14  lane_kv_meta  I32  [2, 16]                  ([0, bi] = base_row, [1, bi] = kv_cap)
// SRFs (4):
//   0  float eps
//   1  int   flags   (bit 0: q_grp_major; bit 1: fold_dq; bit 2: do_idx)
//   2  int   T_slot
//   3  int   qi      (full-attention layer index in 0..9)
// Index space: dim 1 = item in [0 .. 24 * B * T_slot) -> add_tpc(..., 24 * B * T_slot, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

typedef struct { bfloat128 lo; bfloat128 hi; } dqb_bf256_t;

static inline minifloat256 dqb_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

static inline float64 dqb_ld_bf16_lin64(int5 coord, tensor t) {
    const uint64 u = v_u32_ld_tnsr_partial_b(coord, t, 63, 0, SW_UNPACK | SW_UNPCK_16_TO_32, (uint64)0);
    return as_float64(u << 16);
}

static inline dqb_bf256_t dqb_norm_rope64_d256(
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
    dqb_bf256_t res = { dm_f32_pair_to_bf16_linear(r0, n1), dm_f32_pair_to_bf16_linear(n2, n3) };
    return res;
}

static inline bfloat128 dqb_norm_rope64_d128(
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
          tensor q_out, tensor kv_arena_f8, tensor kv_arena_bf16,
          tensor idx_qk, tensor idx_q_norm, tensor idx_k_norm,
          tensor idx_q_out, tensor sx, tensor sw_lin, tensor lane_kv_meta,
          float eps, int flags, int T_slot, int qi) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int fold_dq = (flags >> 1) & 1;
    const int do_idx  = (flags >> 2) & 1;
    const int max_pos = get_dim_size(cos_sin_tab, 1);

    const int64 lane_i = as_int64(read_lane_id_4b_b());
    const float64 rope_sign = v_f32_sel_less_i32_b(lane_i, (int64)32, (float64)-1.0f, (float64)1.0f);

#pragma nounroll
    for (int item = start[1]; item < end[1]; ++item) {
        const int r = item / 24;
        const int h = item - r * 24;

        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pos < 0) continue;

        const int bi        = r / T_slot;
        const int t_in_lane = r - bi * T_slot;

        float64 s_row = 1.0f;
        if (fold_dq && h < 22) {
            s_row = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, sx), 0);
        }

        // ---- h = 0..17: Q (0..15 -> SRAM q_out) and K+V (16..17 -> HBM kv_arena_f8) ----
        if (h < 18) {
            int base_row = 0, kv_cap = 0;
            if (h >= 16) {
                base_row = s_i32_ld_g((__global__ int*)gen_addr((int5){0, bi, 0, 0, 0}, lane_kv_meta));
                kv_cap   = s_i32_ld_g((__global__ int*)gen_addr((int5){1, bi, 0, 0, 0}, lane_kv_meta));
                if ((unsigned int)pos >= (unsigned int)kv_cap) continue;
            }

            int pos_c = pos;
            if ((unsigned int)pos_c >= (unsigned int)max_pos) pos_c = 0;
            const float64 cs = v_f32_ld_tnsr_b((int5){0, pos_c, 0, 0, 0}, cos_sin_tab);
            const float64 cos_dup    = v_f32_mov_dual_group_all_b(cs, DM_ALL_MASK, 0, 1, 0, 1, DM_ALL_DG, cs);
            const float64 sin_signed = v_f32_mov_dual_group_all_b(cs, DM_ALL_MASK, 2, 3, 2, 3, DM_ALL_DG, cs) * rope_sign;

            const int c = h << 8;
            float64 x0 = dqb_ld_bf16_lin64((int5){c +   0, r, 0, 0, 0}, qkvg);
            float64 x1 = dqb_ld_bf16_lin64((int5){c +  64, r, 0, 0, 0}, qkvg);
            float64 x2 = dqb_ld_bf16_lin64((int5){c + 128, r, 0, 0, 0}, qkvg);
            float64 x3 = dqb_ld_bf16_lin64((int5){c + 192, r, 0, 0, 0}, qkvg);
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
            const dqb_bf256_t fin = dqb_norm_rope64_d256(x0, x1, x2, x3, w0, w1, w2, w3, cos_dup, sin_signed, eps);
            if (h < 16) {
                v_bf16_st_tnsr((int5){  0, h & 7, t_in_lane, h >> 3, bi}, q_out, fin.lo);
                v_bf16_st_tnsr((int5){128, h & 7, t_in_lane, h >> 3, bi}, q_out, fin.hi);
            } else {
                const int kh = h - 16;
                const int cv = 4608 + (kh << 8);
                bfloat128 v_lo, v_hi;
                if (fold_dq) {
                    const float64 v0 = dqb_ld_bf16_lin64((int5){cv +   0, r, 0, 0, 0}, qkvg) * (s_row * v_f32_ld_tnsr_b((int5){cv +   0, 0, 0, 0, 0}, sw_lin));
                    const float64 v1 = dqb_ld_bf16_lin64((int5){cv +  64, r, 0, 0, 0}, qkvg) * (s_row * v_f32_ld_tnsr_b((int5){cv +  64, 0, 0, 0, 0}, sw_lin));
                    const float64 v2 = dqb_ld_bf16_lin64((int5){cv + 128, r, 0, 0, 0}, qkvg) * (s_row * v_f32_ld_tnsr_b((int5){cv + 128, 0, 0, 0, 0}, sw_lin));
                    const float64 v3 = dqb_ld_bf16_lin64((int5){cv + 192, r, 0, 0, 0}, qkvg) * (s_row * v_f32_ld_tnsr_b((int5){cv + 192, 0, 0, 0, 0}, sw_lin));
                    v_lo = dm_f32_pair_to_bf16_linear(v0, v1);
                    v_hi = dm_f32_pair_to_bf16_linear(v2, v3);
                } else {
                    v_lo = v_bf16_ld_tnsr_b((int5){cv +   0, r, 0, 0, 0}, qkvg);
                    v_hi = v_bf16_ld_tnsr_b((int5){cv + 128, r, 0, 0, 0}, qkvg);
                }
                minifloat256 fk, fv;
                DM_BF16_QUAD_TO_F8_256(fin.lo, fin.hi, v_lo, v_hi, fk, fv);
                const int layer_base = base_row + qi * (kv_cap * 5);
                const int k_row = layer_base + kh * kv_cap + pos;
                const int v_row = layer_base + (2 + kh) * kv_cap + pos;
                v_f8_st_tnsr((int5){0, k_row, 0, 0, 0}, kv_arena_f8, dqb_clear_neg0_f8(fk));
                v_f8_st_tnsr((int5){0, v_row, 0, 0, 0}, kv_arena_f8, dqb_clear_neg0_f8(fv));
            }
            continue;
        }

        // ---- h = 18..21: Parallel Gate [5120..9215] BF16 FP8 descale (1024 cols per core!) ----
        if (h < 22) {
            if (!fold_dq) continue;
            const int cg0 = 5120 + ((h - 18) << 10);
#pragma nounroll
            for (int off = 0; off < 1024; off += 128) {
                const int cg = cg0 + off;
                const float64 g0 = dqb_ld_bf16_lin64((int5){cg,      r, 0, 0, 0}, qkvg) * (s_row * v_f32_ld_tnsr_b((int5){cg,      0, 0, 0, 0}, sw_lin));
                const float64 g1 = dqb_ld_bf16_lin64((int5){cg + 64, r, 0, 0, 0}, qkvg) * (s_row * v_f32_ld_tnsr_b((int5){cg + 64, 0, 0, 0, 0}, sw_lin));
                v_bf16_st_tnsr((int5){cg, r, 0, 0, 0}, qkvg, dm_f32_pair_to_bf16_linear(g0, g1));
            }
            continue;
        }

        // ---- h = 22..23: Indexer Q_idx + K_raw + K_comp (100% BF16 untouched!) ----
        if (!do_idx) continue;
        int pos_c = pos;
        if ((unsigned int)pos_c >= (unsigned int)max_pos) pos_c = 0;
        const float64 cs = v_f32_ld_tnsr_b((int5){0, pos_c, 0, 0, 0}, cos_sin_tab);
        const float64 cos_dup    = v_f32_mov_dual_group_all_b(cs, DM_ALL_MASK, 0, 1, 0, 1, DM_ALL_DG, cs);
        const float64 sin_signed = v_f32_mov_dual_group_all_b(cs, DM_ALL_MASK, 2, 3, 2, 3, DM_ALL_DG, cs) * rope_sign;
        const float64 iqw0 = v_f32_ld_tnsr_b((int5){ 0, 0, 0, 0, 0}, idx_q_norm);
        const float64 iqw1 = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, idx_q_norm);

        int raw_base = 0, comp_base = 0, kv_cap = 0, comp_cap = 0;
        if (h == 23) {
            const int base_row = s_i32_ld_g((__global__ int*)gen_addr((int5){0, bi, 0, 0, 0}, lane_kv_meta));
            kv_cap   = s_i32_ld_g((__global__ int*)gen_addr((int5){1, bi, 0, 0, 0}, lane_kv_meta));
            comp_cap = kv_cap >> 2;
            raw_base  = base_row + qi * (kv_cap * 5) + (kv_cap << 2);
            comp_base = base_row + 50 * kv_cap + qi * (comp_cap + (comp_cap >> 1));
        }

        const int blk = pos >> 2;
        const int do_comp = (h == 23) && ((pos & 3) == 3) && ((unsigned int)blk < (unsigned int)comp_cap);
        if (h == 23 && ((unsigned int)pos < (unsigned int)kv_cap)) {
            v_bf16_st_tnsr((int5){0, raw_base + pos, 0, 0, 0}, kv_arena_bf16, v_bf16_ld_tnsr_b((int5){512, r, 0, 0, 0}, idx_qk));
        }
        const int ih_lo = (h == 22) ? 0 : 2;
        const int ih_hi = (h == 22) ? 2 : (do_comp ? 5 : 4);
#pragma nounroll
        for (int ih = ih_lo; ih < ih_hi; ++ih) {
            float64 ix0, ix1, iw0, iw1, c_use, s_use;
            if (ih < 4) {
                const int ci = ih << 7;
                ix0 = dqb_ld_bf16_lin64((int5){ci,      r, 0, 0, 0}, idx_qk);
                ix1 = dqb_ld_bf16_lin64((int5){ci + 64, r, 0, 0, 0}, idx_qk);
                iw0 = iqw0; iw1 = iqw1; c_use = cos_dup; s_use = sin_signed;
            } else {
                float64 sum_lo = dqb_ld_bf16_lin64((int5){512, r, 0, 0, 0}, idx_qk);
                float64 sum_hi = dqb_ld_bf16_lin64((int5){576, r, 0, 0, 0}, idx_qk);
#pragma nounroll
                for (int j = 1; j <= 3; ++j) {
                    const int p_prev = pos - j;
                    if (t_in_lane >= j && s_i32_ld_g((__global__ int*)gen_addr((int5){r - j, 0, 0, 0, 0}, positions)) == p_prev) {
                        sum_lo += dqb_ld_bf16_lin64((int5){512, r - j, 0, 0, 0}, idx_qk);
                        sum_hi += dqb_ld_bf16_lin64((int5){576, r - j, 0, 0, 0}, idx_qk);
                    } else {
                        sum_lo += dqb_ld_bf16_lin64((int5){ 0, raw_base + p_prev, 0, 0, 0}, kv_arena_bf16);
                        sum_hi += dqb_ld_bf16_lin64((int5){64, raw_base + p_prev, 0, 0, 0}, kv_arena_bf16);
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
            const bfloat128 ifin = dqb_norm_rope64_d128(ix0, ix1, iw0, iw1, c_use, s_use, eps);
            if (ih < 4) v_bf16_st_tnsr((int5){0, ih, r, 0, 0}, idx_q_out, ifin);
            else        v_bf16_st_tnsr((int5){0, comp_base + blk, 0, 0, 0}, kv_arena_bf16, ifin);
        }
    }
}
