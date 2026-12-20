// SPDX-License-Identifier: Apache-2.0
// Decode V8.10 Core-Per-Head 24-TPC Batched QSA Pre-Attention (FP8 KV Buddy Arena):
//   Re-indexes `opt_dec_v4_qsa_pre_batch_f8kv.c` so Core `h` (0..23) stays pinned to head/slice `h`
//   across all `B * T_slot` rows:
//     - ZERO integer divisions (`item / 24`, `r / T_slot` completely eliminated!)
//     - `q_norm`, `k_norm`, `idx_q_norm`, `idx_k_norm`, and `sw_lin` hoisted ONCE outside the row loop!
//     - Full 128-element `v_bf16_ld_tnsr_b` loads replace 4x partial unpack loads!
//     - 100.000000% BIT-EXACT to `opt_dec_v4_qsa_pre_batch_f8kv.c`!
//
// Tensors (15 <= 16 TPC limit, identical ABI to v4_qsa_pre_batch_f8kv):
//   0  qkvg          BF16 [9216, B * T_slot]
//   1  q_norm        F32  [256]
//   2  k_norm        F32  [256]
//   3  cos_sin_tab   F32  [64, max_pos]
//   4  positions     I32  [B * T_slot]
//   5  q_out         BF16 [256, 8, T_slot, 2, B]
//   6  kv_arena_f8   F8   [256, arena_rows]
//   7  kv_arena_bf16 BF16 [128, arena_rows]
//   8  idx_qk        BF16 [640, B * T_slot]
//   9  idx_q_norm    F32  [128]
//  10  idx_k_norm    F32  [128]
//  11  idx_q_out     BF16 [128, 4, B * T_slot]
//  12  sx            F32  [64, B * T_slot]
//  13  sw_lin        F32  [9216]
//  14  lane_kv_meta  I32  [2, 16]
// SRFs (5): eps, flags, T_slot, qi, B_lanes
// Index space: dim 1 = h in [0 .. 24) on 24 TPCs (exact 1 core per head/slice!).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 qp8_sw[16];  // 4 KiB VLM for hoisted sw_lin (1024 floats for h=18..21, or 512 for h=16..17)

typedef struct { bfloat128 lo; bfloat128 hi; } qp8_bf256_t;

static inline minifloat256 qp8_clear_neg0_f8(minifloat256 q) {
    const uchar256 u = *((const uchar256*)&q);
    const uchar256 c = v_u8_sel_eq_u8_b(u, (unsigned char)0x80u, (unsigned char)0x00u, u);
    return *((const minifloat256*)&c);
}

static inline qp8_bf256_t qp8_norm_rope64_d256(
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
    qp8_bf256_t res = { dm_f32_pair_to_bf16_linear(r0, n1), dm_f32_pair_to_bf16_linear(n2, n3) };
    return res;
}

static inline bfloat128 qp8_norm_rope64_d128(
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
          float eps, int flags, int T_slot, int qi, int B_lanes) {
    cache_invalidate(SW_D);
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int fold_dq = (flags >> 1) & 1;
    const int do_idx  = (flags >> 2) & 1;
    const int max_pos = get_dim_size(cos_sin_tab, 1);
    const int T_total = B_lanes * T_slot;

    const int64 lane_i = as_int64(read_lane_id_4b_b());
    const float64 rope_sign = v_f32_sel_less_i32_b(lane_i, (int64)32, (float64)-1.0f, (float64)1.0f);

#pragma clang loop unroll(disable)
    for (int h = start[1]; h < end[1]; ++h) {
        if (h < 18) {
            // Hoist norm weights & sw_lin ONCE for all B * T_slot rows!
            const int c = h << 8;
            const float64 w0 = v_f32_ld_tnsr_b((int5){  0, 0, 0, 0, 0}, (h < 16) ? q_norm : k_norm);
            const float64 w1 = v_f32_ld_tnsr_b((int5){ 64, 0, 0, 0, 0}, (h < 16) ? q_norm : k_norm);
            const float64 w2 = v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, (h < 16) ? q_norm : k_norm);
            const float64 w3 = v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, (h < 16) ? q_norm : k_norm);
            const int kh = h - 16;
            const int cv = 4608 + (kh << 8);
            if (fold_dq) {
                qp8_sw[0] = v_f32_ld_tnsr_b((int5){c +   0, 0, 0, 0, 0}, sw_lin);
                qp8_sw[1] = v_f32_ld_tnsr_b((int5){c +  64, 0, 0, 0, 0}, sw_lin);
                qp8_sw[2] = v_f32_ld_tnsr_b((int5){c + 128, 0, 0, 0, 0}, sw_lin);
                qp8_sw[3] = v_f32_ld_tnsr_b((int5){c + 192, 0, 0, 0, 0}, sw_lin);
                if (h >= 16) {
                    qp8_sw[4] = v_f32_ld_tnsr_b((int5){cv +   0, 0, 0, 0, 0}, sw_lin);
                    qp8_sw[5] = v_f32_ld_tnsr_b((int5){cv +  64, 0, 0, 0, 0}, sw_lin);
                    qp8_sw[6] = v_f32_ld_tnsr_b((int5){cv + 128, 0, 0, 0, 0}, sw_lin);
                    qp8_sw[7] = v_f32_ld_tnsr_b((int5){cv + 192, 0, 0, 0, 0}, sw_lin);
                }
            }
            const int q_g = h & 7;
            const int q_k = h >> 3;
#pragma clang loop unroll(disable)
            for (int bi = 0; bi < B_lanes; ++bi) {
                int k_base = 0, v_base = 0, kv_cap = 0;
                if (h >= 16) {
                    const int base_row = s_i32_ld_g((__global__ int*)gen_addr((int5){0, bi, 0, 0, 0}, lane_kv_meta));
                    kv_cap             = s_i32_ld_g((__global__ int*)gen_addr((int5){1, bi, 0, 0, 0}, lane_kv_meta));
                    const int lb       = base_row + qi * (kv_cap * 5);
                    k_base             = lb + kh * kv_cap;
                    v_base             = lb + (2 + kh) * kv_cap;
                }
                const int r_base = bi * T_slot;
#pragma clang loop unroll(disable)
                for (int t = 0; t < T_slot; ++t) {
                    const int r = r_base + t;
                    const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
                    if (pos < 0) continue;
                    if (h >= 16 && (unsigned int)pos >= (unsigned int)kv_cap) continue;

                    int pos_c = pos;
                    if ((unsigned int)pos_c >= (unsigned int)max_pos) pos_c = 0;
                    const float64 cs = v_f32_ld_tnsr_b((int5){0, pos_c, 0, 0, 0}, cos_sin_tab);
                    const float64 cos_dup    = v_f32_mov_dual_group_all_b(cs, DM_ALL_MASK, 0, 1, 0, 1, DM_ALL_DG, cs);
                    const float64 sin_signed = v_f32_mov_dual_group_all_b(cs, DM_ALL_MASK, 2, 3, 2, 3, DM_ALL_DG, cs) * rope_sign;

                    const float128 p0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c,       r, 0, 0, 0}, qkvg), SW_LINEAR);
                    const float128 p1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, qkvg), SW_LINEAR);
                    float64 x0 = p0.v1, x1 = p0.v2, x2 = p1.v1, x3 = p1.v2;
                    float64 s_row = 1.0f;
                    if (fold_dq) {
                        s_row = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, sx), 0);
                        x0 = dm_bf16_round64(x0 * (s_row * qp8_sw[0]));
                        x1 = dm_bf16_round64(x1 * (s_row * qp8_sw[1]));
                        x2 = dm_bf16_round64(x2 * (s_row * qp8_sw[2]));
                        x3 = dm_bf16_round64(x3 * (s_row * qp8_sw[3]));
                    }
                    const qp8_bf256_t fin = qp8_norm_rope64_d256(x0, x1, x2, x3, w0, w1, w2, w3, cos_dup, sin_signed, eps);
                    if (h < 16) {
                        v_bf16_st_tnsr((int5){  0, q_g, t, q_k, bi}, q_out, fin.lo);
                        v_bf16_st_tnsr((int5){128, q_g, t, q_k, bi}, q_out, fin.hi);
                    } else {
                        bfloat128 v_lo, v_hi;
                        if (fold_dq) {
                            const float128 vp0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cv,       r, 0, 0, 0}, qkvg), SW_LINEAR);
                            const float128 vp1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cv + 128, r, 0, 0, 0}, qkvg), SW_LINEAR);
                            v_lo = dm_f32_pair_to_bf16_linear(vp0.v1 * (s_row * qp8_sw[4]), vp0.v2 * (s_row * qp8_sw[5]));
                            v_hi = dm_f32_pair_to_bf16_linear(vp1.v1 * (s_row * qp8_sw[6]), vp1.v2 * (s_row * qp8_sw[7]));
                        } else {
                            v_lo = v_bf16_ld_tnsr_b((int5){cv,       r, 0, 0, 0}, qkvg);
                            v_hi = v_bf16_ld_tnsr_b((int5){cv + 128, r, 0, 0, 0}, qkvg);
                        }
                        minifloat256 fk, fv;
                        DM_BF16_QUAD_TO_F8_256(fin.lo, fin.hi, v_lo, v_hi, fk, fv);
                        v_f8_st_tnsr((int5){0, k_base + pos, 0, 0, 0}, kv_arena_f8, qp8_clear_neg0_f8(fk));
                        v_f8_st_tnsr((int5){0, v_base + pos, 0, 0, 0}, kv_arena_f8, qp8_clear_neg0_f8(fv));
                    }
                }
            }
            continue;
        }

        if (h < 22) {
            if (!fold_dq) continue;
            const int cg0 = 5120 + ((h - 18) << 10);
#pragma clang loop unroll(disable)
            for (int i = 0; i < 16; ++i) {
                qp8_sw[i] = v_f32_ld_tnsr_b((int5){cg0 + (i << 6), 0, 0, 0, 0}, sw_lin);
            }
#pragma clang loop unroll(disable)
            for (int r = 0; r < T_total; ++r) {
                const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
                if (pos < 0) continue;
                const float64 s_row = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, sx), 0);
#pragma clang loop unroll(disable)
                for (int i = 0; i < 8; ++i) {
                    const int cg = cg0 + (i << 7);
                    const float128 gp = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){cg, r, 0, 0, 0}, qkvg), SW_LINEAR);
                    const float64 g0 = gp.v1 * (s_row * qp8_sw[2 * i + 0]);
                    const float64 g1 = gp.v2 * (s_row * qp8_sw[2 * i + 1]);
                    v_bf16_st_tnsr((int5){cg, r, 0, 0, 0}, qkvg, dm_f32_pair_to_bf16_linear(g0, g1));
                }
            }
            continue;
        }

        if (!do_idx) continue;
        const float64 iqw0 = v_f32_ld_tnsr_b((int5){ 0, 0, 0, 0, 0}, idx_q_norm);
        const float64 iqw1 = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, idx_q_norm);
        const float64 ikw0 = v_f32_ld_tnsr_b((int5){ 0, 0, 0, 0, 0}, idx_k_norm);
        const float64 ikw1 = v_f32_ld_tnsr_b((int5){64, 0, 0, 0, 0}, idx_k_norm);
#pragma clang loop unroll(disable)
        for (int bi = 0; bi < B_lanes; ++bi) {
            int raw_base = 0, comp_base = 0, kv_cap = 0, comp_cap = 0;
            if (h == 23) {
                const int base_row = s_i32_ld_g((__global__ int*)gen_addr((int5){0, bi, 0, 0, 0}, lane_kv_meta));
                kv_cap             = s_i32_ld_g((__global__ int*)gen_addr((int5){1, bi, 0, 0, 0}, lane_kv_meta));
                comp_cap           = kv_cap >> 2;
                raw_base           = base_row + qi * (kv_cap * 5) + (kv_cap << 2);
                comp_base          = base_row + 50 * kv_cap + qi * (comp_cap + (comp_cap >> 1));
            }
            const int r_base = bi * T_slot;
#pragma clang loop unroll(disable)
            for (int t = 0; t < T_slot; ++t) {
                const int r = r_base + t;
                const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
                if (pos < 0) continue;
                int pos_c = pos;
                if ((unsigned int)pos_c >= (unsigned int)max_pos) pos_c = 0;
                const float64 cs = v_f32_ld_tnsr_b((int5){0, pos_c, 0, 0, 0}, cos_sin_tab);
                const float64 cos_dup    = v_f32_mov_dual_group_all_b(cs, DM_ALL_MASK, 0, 1, 0, 1, DM_ALL_DG, cs);
                const float64 sin_signed = v_f32_mov_dual_group_all_b(cs, DM_ALL_MASK, 2, 3, 2, 3, DM_ALL_DG, cs) * rope_sign;

                const int blk = pos >> 2;
                const int do_comp = (h == 23) && ((pos & 3) == 3) && ((unsigned int)blk < (unsigned int)comp_cap);
                if (h == 23 && ((unsigned int)pos < (unsigned int)kv_cap)) {
                    v_bf16_st_tnsr((int5){0, raw_base + pos, 0, 0, 0}, kv_arena_bf16, v_bf16_ld_tnsr_b((int5){512, r, 0, 0, 0}, idx_qk));
                }
                const int ih_lo = (h == 22) ? 0 : 2;
                const int ih_hi = (h == 22) ? 2 : (do_comp ? 5 : 4);
#pragma clang loop unroll(disable)
                for (int ih = ih_lo; ih < ih_hi; ++ih) {
                    float64 ix0, ix1, iw0, iw1, c_use, s_use;
                    if (ih < 4) {
                        const float128 ip = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){ih << 7, r, 0, 0, 0}, idx_qk), SW_LINEAR);
                        ix0 = ip.v1; ix1 = ip.v2;
                        iw0 = iqw0; iw1 = iqw1; c_use = cos_dup; s_use = sin_signed;
                    } else {
                        const float128 cur = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){512, r, 0, 0, 0}, idx_qk), SW_LINEAR);
                        float64 sum_lo = cur.v1, sum_hi = cur.v2;
#pragma clang loop unroll(disable)
                        for (int j = 1; j <= 3; ++j) {
                            const int p_prev = pos - j;
                            float128 pv;
                            if (t >= j && s_i32_ld_g((__global__ int*)gen_addr((int5){r - j, 0, 0, 0, 0}, positions)) == p_prev) {
                                pv = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){512, r - j, 0, 0, 0}, idx_qk), SW_LINEAR);
                            } else {
                                pv = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){0, raw_base + p_prev, 0, 0, 0}, kv_arena_bf16), SW_LINEAR);
                            }
                            sum_lo += pv.v1; sum_hi += pv.v2;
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
                    const bfloat128 ifin = qp8_norm_rope64_d128(ix0, ix1, iw0, iw1, c_use, s_use, eps);
                    if (ih < 4) v_bf16_st_tnsr((int5){0, ih, r, 0, 0}, idx_q_out, ifin);
                    else        v_bf16_st_tnsr((int5){0, comp_base + blk, 0, 0, 0}, kv_arena_bf16, ifin);
                }
            }
        }
    }
}
