// SPDX-License-Identifier: Apache-2.0
// Phase 6B Optimized Direct-SCAL Gaudi2 TPC-C Kernel:
//   Qwen4-35B-A3B QSA Pre-Attention (< 24 KiB L1I-resident, LUT-free, 256B Interleaved Vector Path +
//   2-Way DM_RSQRT2_FMA + 1-Cycle DG-Swap Partial NeoX RoPE-64!).
//
// 100% ABI/tensor-compatible drop-in replacement for `qwen4_qsa_pre.c`:
//   Tensors (16): qkvg, q_norm, k_norm, cos_sin_tab, positions, q_out, k_cache, v_cache,
//                 idx_qk, idx_q_norm, idx_k_norm, idx_q_out, raw_k_cache, comp_k_cache, sx, sw_lin
//   SRFs (2):     S0 float eps (1e-6f), S1 int flags (bit 0: q_grp_major; bit 1: fold_dq; bit 2: do_idx; bit 3: sw_int)
#pragma clang fp contract(off)

#include "direct_math.h"

#define OPT_ROW_SUM2(VS0, VS1, C4, C2, C1) do {                                                          \
    (VS0) += v_f32_mov_dual_group_all_b((VS0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (VS0));               \
    (VS1) += v_f32_mov_dual_group_all_b((VS1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (VS1));               \
    (VS0) += v_f32_mov_dual_group_all_b((VS0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (VS0));               \
    (VS1) += v_f32_mov_dual_group_all_b((VS1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (VS1));               \
    (VS0) += v_f32_mov_group_b((VS0), DM_ALL_MASK, DM_SWAP_GRP, (VS0));                                  \
    (VS1) += v_f32_mov_group_b((VS1), DM_ALL_MASK, DM_SWAP_GRP, (VS1));                                  \
    (VS0) += v_f32_shuffle_b((VS0), (C4), 0, (VS0));                                                     \
    (VS1) += v_f32_shuffle_b((VS1), (C4), 0, (VS1));                                                     \
    (VS0) += v_f32_shuffle_b((VS0), (C2), 0, (VS0));                                                     \
    (VS1) += v_f32_shuffle_b((VS1), (C2), 0, (VS1));                                                     \
    (VS0) += v_f32_shuffle_b((VS0), (C1), 0, (VS0));                                                     \
    (VS1) += v_f32_shuffle_b((VS1), (C1), 0, (VS1));                                                     \
} while (0)

#define OPT_ROPE_DG_WR (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1)

__local__ float64 op_we[6];
__local__ float64 op_wo[6];
__local__ float64 op_dqe[4];
__local__ float64 op_dqo[4];

typedef struct {
    bfloat128 a_lo, a_hi;
    bfloat128 b_lo, b_hi;
} opt_bf256_pair_t;

typedef struct {
    bfloat128 a, b;
} opt_bf128_pair_t;

// Compact 64-element deinterleave: [0..63] -> even [0,2..62] in DG0..1, odd [1,3..63] in DG0..1.
static inline float64_pair_t opt_deilv64(float64 lo, uchar256 shuf_eo, int64 pick_hi) {
    const float64 a_lo = v_f32_shuffle_b(lo, shuf_eo, 0, lo);
    const float64 b_lo = v_f32_shuffle_b(v_f32_mov_group_b(lo, DM_ALL_MASK, DM_SWAP_GRP, lo), shuf_eo, 0, lo);
    const float64 m_lo = as_float64(v_i32_sel_eq_i32_b(pick_hi, (int64)1, as_int64(b_lo), as_int64(a_lo)));
    const float64 sw_lo = v_f32_mov_group_b(m_lo, DM_ALL_MASK, DM_SWAP_GRP, m_lo);
    float64 ev = m_lo;
    ev = v_f32_mov_dual_group_b(sw_lo, DM_ALL_MASK, 1, 0, MkWr(0, 1), ev);
    ev = v_f32_mov_dual_group_b(m_lo,  DM_ALL_MASK, 2, 1, MkWr(1, 0), ev);
    ev = v_f32_mov_dual_group_b(sw_lo, DM_ALL_MASK, 3, 1, MkWr(0, 1), ev);
    float64 od = sw_lo;
    od = v_f32_mov_dual_group_b(m_lo,  DM_ALL_MASK, 1, 0, MkWr(0, 1), od);
    od = v_f32_mov_dual_group_b(sw_lo, DM_ALL_MASK, 2, 1, MkWr(1, 0), od);
    od = v_f32_mov_dual_group_b(m_lo,  DM_ALL_MASK, 3, 1, MkWr(0, 1), od);
    float64_pair_t res = {ev, od};
    return res;
}

static inline opt_bf256_pair_t opt_norm_rope64_d256_x2(
    float64_pair_t pa0, float64_pair_t pa1,
    float64_pair_t pb0, float64_pair_t pb1,
    float64 w0e, float64 w0o, float64 w1e, float64 w1o,
    float64 c_ev, float64 c_od, float64 s_ev, float64 s_od,
    float eps, uchar256 c4, uchar256 c2, uchar256 c1)
{
    float64 sqa = v_f32_mac_b(pa0.v1, pa0.v1, pa0.v2 * pa0.v2);
    float64 sqb = v_f32_mac_b(pb0.v1, pb0.v1, pb0.v2 * pb0.v2);
    sqa = v_f32_mac_b(pa1.v1, pa1.v1, sqa);
    sqb = v_f32_mac_b(pb1.v1, pb1.v1, sqb);
    sqa = v_f32_mac_b(pa1.v2, pa1.v2, sqa);
    sqb = v_f32_mac_b(pb1.v2, pb1.v2, sqb);

    OPT_ROW_SUM2(sqa, sqb, c4, c2, c1);
    float64 rra, rrb;
    DM_RSQRT2_FMA(sqa * (1.0f / 256.0f) + eps, sqb * (1.0f / 256.0f) + eps, rra, rrb);

    float64_pair_t na0_raw = { (pa0.v1 * rra) * w0e, (pa0.v2 * rra) * w0o };
    float64_pair_t nb0_raw = { (pb0.v1 * rrb) * w0e, (pb0.v2 * rrb) * w0o };
    const float64_pair_t na0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(na0_raw));
    const float64_pair_t nb0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(nb0_raw));

    const float64 swa_e = v_f32_mov_dual_group_all_b(na0.v1, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, na0.v1);
    const float64 swa_o = v_f32_mov_dual_group_all_b(na0.v2, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, na0.v2);
    const float64 swb_e = v_f32_mov_dual_group_all_b(nb0.v1, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, nb0.v1);
    const float64 swb_o = v_f32_mov_dual_group_all_b(nb0.v2, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, nb0.v2);

    float64_pair_t ra0 = { na0.v1 * c_ev + swa_e * s_ev, na0.v2 * c_od + swa_o * s_od };
    float64_pair_t rb0 = { nb0.v1 * c_ev + swb_e * s_ev, nb0.v2 * c_od + swb_o * s_od };
    float64_pair_t ra1 = { (pa1.v1 * rra) * w1e, (pa1.v2 * rra) * w1o };
    float64_pair_t rb1 = { (pb1.v1 * rrb) * w1e, (pb1.v2 * rrb) * w1o };

    opt_bf256_pair_t out;
    out.a_lo = v_convert_f32_to_bf16_all_b(ra0);
    out.a_hi = v_convert_f32_to_bf16_all_b(ra1);
    out.b_lo = v_convert_f32_to_bf16_all_b(rb0);
    out.b_hi = v_convert_f32_to_bf16_all_b(rb1);
    return out;
}

static inline opt_bf128_pair_t opt_norm_rope64_d128_x2(
    float64_pair_t pa, float64_pair_t pb,
    float64 we, float64 wo,
    float64 c_ev, float64 c_od, float64 s_ev, float64 s_od,
    float eps, uchar256 c4, uchar256 c2, uchar256 c1)
{
    float64 sqa = v_f32_mac_b(pa.v1, pa.v1, pa.v2 * pa.v2);
    float64 sqb = v_f32_mac_b(pb.v1, pb.v1, pb.v2 * pb.v2);
    OPT_ROW_SUM2(sqa, sqb, c4, c2, c1);
    float64 rra, rrb;
    DM_RSQRT2_FMA(sqa * (1.0f / 128.0f) + eps, sqb * (1.0f / 128.0f) + eps, rra, rrb);

    float64_pair_t na_raw = { (pa.v1 * rra) * we, (pa.v2 * rra) * wo };
    float64_pair_t nb_raw = { (pb.v1 * rrb) * we, (pb.v2 * rrb) * wo };
    const float64_pair_t na = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(na_raw));
    const float64_pair_t nb = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(nb_raw));

    const float64 swa_e = v_f32_mov_dual_group_all_b(na.v1, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, na.v1);
    const float64 swa_o = v_f32_mov_dual_group_all_b(na.v2, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, na.v2);
    const float64 swb_e = v_f32_mov_dual_group_all_b(nb.v1, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, nb.v1);
    const float64 swb_o = v_f32_mov_dual_group_all_b(nb.v2, DM_ALL_MASK, 1, 0, 2, 3, DM_ALL_DG, nb.v2);

    float64_pair_t ra = { na.v1 * c_ev + swa_e * s_ev, na.v2 * c_od + swa_o * s_od };
    float64_pair_t rb = { nb.v1 * c_ev + swb_e * s_ev, nb.v2 * c_od + swb_o * s_od };
    opt_bf128_pair_t out = { v_convert_f32_to_bf16_all_b(ra), v_convert_f32_to_bf16_all_b(rb) };
    return out;
}

void main(tensor qkvg, tensor q_norm, tensor k_norm, tensor cos_sin_tab, tensor positions,
          tensor q_out, tensor k_cache, tensor v_cache,
          tensor idx_qk, tensor idx_q_norm, tensor idx_k_norm,
          tensor idx_q_out, tensor raw_k_cache, tensor comp_k_cache,
          tensor sx, tensor sw_lin,
          float eps, int flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int q_grp_major = flags & 1;
    const int fold_dq     = (flags >> 1) & 1;
    const int do_idx      = (flags >> 2) & 1;
    const int sw_int      = (flags >> 3) & 1;

    const uint64 lid = read_lane_id_4b_b();
    const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
    const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
    const int64 pick_hi = (int64)((lid >> 2) & 1u);

    const uint64 lanes8 = lid & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4_u);
    const uchar256 c2 = *((const uchar256*)&c2_u);
    const uchar256 c1 = *((const uchar256*)&c1_u);

    // Pre-interleave all 6 norm weight chunks (qw0, qw1, kw0, kw1, iqw, ikw) via 1-site loop!
    const int n_wchunks = do_idx ? 6 : 4;
#pragma nounroll
    for (int wi = 0; wi < n_wchunks; ++wi) {
        float64 lo, hi;
        if (wi == 0)      { lo = v_f32_ld_tnsr_b((int5){  0, 0, 0, 0, 0}, q_norm);     hi = v_f32_ld_tnsr_b((int5){ 64, 0, 0, 0, 0}, q_norm); }
        else if (wi == 1) { lo = v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, q_norm);     hi = v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, q_norm); }
        else if (wi == 2) { lo = v_f32_ld_tnsr_b((int5){  0, 0, 0, 0, 0}, k_norm);     hi = v_f32_ld_tnsr_b((int5){ 64, 0, 0, 0, 0}, k_norm); }
        else if (wi == 3) { lo = v_f32_ld_tnsr_b((int5){128, 0, 0, 0, 0}, k_norm);     hi = v_f32_ld_tnsr_b((int5){192, 0, 0, 0, 0}, k_norm); }
        else if (wi == 4) { lo = v_f32_ld_tnsr_b((int5){  0, 0, 0, 0, 0}, idx_q_norm); hi = v_f32_ld_tnsr_b((int5){ 64, 0, 0, 0, 0}, idx_q_norm); }
        else              { lo = v_f32_ld_tnsr_b((int5){  0, 0, 0, 0, 0}, idx_k_norm); hi = v_f32_ld_tnsr_b((int5){ 64, 0, 0, 0, 0}, idx_k_norm); }
        const float64_pair_t eo = dm_deinterleave_f32_128(lo, hi, shuf_eo, pick_hi);
        op_we[wi] = eo.v1;
        op_wo[wi] = eo.v2;
    }

    const float64 qw0e = op_we[0], qw0o = op_wo[0];
    const float64 qw1e = op_we[1], qw1o = op_wo[1];
    const float64 kw0e = op_we[2], kw0o = op_wo[2];
    const float64 kw1e = op_we[3], kw1o = op_wo[3];

    const int64 lane_i = as_int64(lid);
    float64 rope_sign_eo = v_f32_sel_less_i32_b(lane_i, (int64)16, (float64)-1.0f, (float64)1.0f);
    rope_sign_eo = v_f32_sel_less_i32_b(lane_i, (int64)32, rope_sign_eo, (float64)0.0f);

    const int max_pos  = get_dim_size(cos_sin_tab, 1);
    const int kv_cap   = get_dim_size(k_cache, 1);
    const int raw_cap  = get_dim_size(raw_k_cache, 1);
    const int comp_cap = get_dim_size(comp_k_cache, 1);
    const float64 one = 1.0f;

#pragma nounroll
    for (int r = start[1]; r < end[1]; ++r) {
        const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (pos < 0) continue;

        int pos_c = pos;
        if ((unsigned int)pos_c >= (unsigned int)max_pos) pos_c = 0;
        const float64_pair_t cs_eo = opt_deilv64(v_f32_ld_tnsr_b((int5){0, pos_c, 0, 0, 0}, cos_sin_tab), shuf_eo, pick_hi);
        const float64 c_ev = v_f32_mov_dual_group_all_b(cs_eo.v1, DM_ALL_MASK, 0, 0, 2, 3, OPT_ROPE_DG_WR, one);
        const float64 c_od = v_f32_mov_dual_group_all_b(cs_eo.v2, DM_ALL_MASK, 0, 0, 2, 3, OPT_ROPE_DG_WR, one);
        const float64 s_ev = v_f32_mov_dual_group_all_b(cs_eo.v1, DM_ALL_MASK, 1, 1, 2, 3, DM_ALL_DG, cs_eo.v1) * rope_sign_eo;
        const float64 s_od = v_f32_mov_dual_group_all_b(cs_eo.v2, DM_ALL_MASK, 1, 1, 2, 3, DM_ALL_DG, cs_eo.v2) * rope_sign_eo;

        const int kv_ok = ((unsigned int)pos < (unsigned int)kv_cap);
        const int n_pairs = kv_ok ? 9 : 8;  // pairs 0..7 = Q (16 heads), pair 8 = K (2 heads)

        float64 s_row = 1.0f;
        if (fold_dq) {
            s_row = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, sx));
        }

        // ---- 1. Single-site Q (pairs 0..7) + K (pair 8) 2-way pipelined Norm + RoPE-64! ----
#pragma nounroll
        for (int p = 0; p < n_pairs; ++p) {
            const int ca = p << 9;
            float64_pair_t pa0, pa1, pb0, pb1;
            if (!fold_dq) {
                pa0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ca,       r, 0, 0, 0}, qkvg));
                pa1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ca + 128, r, 0, 0, 0}, qkvg));
                pb0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ca + 256, r, 0, 0, 0}, qkvg));
                pb1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ca + 384, r, 0, 0, 0}, qkvg));
            } else {
#pragma nounroll
                for (int k = 0; k < 4; ++k) {
                    const int ck = ca + (k << 7);
                    const float64_pair_t xv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ck, r, 0, 0, 0}, qkvg));
                    const float64 sl0 = v_f32_ld_tnsr_b((int5){ck,      0, 0, 0, 0}, sw_lin);
                    const float64 sl1 = v_f32_ld_tnsr_b((int5){ck + 64, 0, 0, 0, 0}, sw_lin);
                    float64_pair_t swv = {sl0, sl1};
                    if (!sw_int) swv = dm_deinterleave_f32_128(sl0, sl1, shuf_eo, pick_hi);
                    float64_pair_t dq = { xv.v1 * (s_row * swv.v1), xv.v2 * (s_row * swv.v2) };
                    const float64_pair_t rq = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(dq));
                    op_dqe[k] = rq.v1;
                    op_dqo[k] = rq.v2;
                }
                pa0.v1 = op_dqe[0]; pa0.v2 = op_dqo[0];
                pa1.v1 = op_dqe[1]; pa1.v2 = op_dqo[1];
                pb0.v1 = op_dqe[2]; pb0.v2 = op_dqo[2];
                pb1.v1 = op_dqe[3]; pb1.v2 = op_dqo[3];
            }
            const float64 w0e = (p < 8) ? qw0e : kw0e;
            const float64 w0o = (p < 8) ? qw0o : kw0o;
            const float64 w1e = (p < 8) ? qw1e : kw1e;
            const float64 w1o = (p < 8) ? qw1o : kw1o;
            const opt_bf256_pair_t fin = opt_norm_rope64_d256_x2(
                pa0, pa1, pb0, pb1, w0e, w0o, w1e, w1o, c_ev, c_od, s_ev, s_od, eps, c4, c2, c1);
            if (p < 8) {
                const int h = p << 1;
                if (q_grp_major) {
                    const int kh = h >> 3;
                    const int g = h & 7;
                    v_bf16_st_tnsr((int5){  0, g,     r, kh, 0}, q_out, fin.a_lo);
                    v_bf16_st_tnsr((int5){128, g,     r, kh, 0}, q_out, fin.a_hi);
                    v_bf16_st_tnsr((int5){  0, g + 1, r, kh, 0}, q_out, fin.b_lo);
                    v_bf16_st_tnsr((int5){128, g + 1, r, kh, 0}, q_out, fin.b_hi);
                } else {
                    v_bf16_st_tnsr((int5){  0, h,     r, 0, 0}, q_out, fin.a_lo);
                    v_bf16_st_tnsr((int5){128, h,     r, 0, 0}, q_out, fin.a_hi);
                    v_bf16_st_tnsr((int5){  0, h + 1, r, 0, 0}, q_out, fin.b_lo);
                    v_bf16_st_tnsr((int5){128, h + 1, r, 0, 0}, q_out, fin.b_hi);
                }
            } else {
                v_bf16_st_tnsr((int5){  0, pos, 0, 0, 0}, k_cache, fin.a_lo);
                v_bf16_st_tnsr((int5){128, pos, 0, 0, 0}, k_cache, fin.a_hi);
                v_bf16_st_tnsr((int5){  0, pos, 1, 0, 0}, k_cache, fin.b_lo);
                v_bf16_st_tnsr((int5){128, pos, 1, 0, 0}, k_cache, fin.b_hi);
            }
        }

        // ---- 2. V scatter + optional Gate FP8 de-scale ----
        if (!fold_dq) {
            if (kv_ok) {
                const bfloat128 v00 = v_bf16_ld_tnsr_b((int5){4608, r, 0, 0, 0}, qkvg);
                const bfloat128 v01 = v_bf16_ld_tnsr_b((int5){4736, r, 0, 0, 0}, qkvg);
                const bfloat128 v10 = v_bf16_ld_tnsr_b((int5){4864, r, 0, 0, 0}, qkvg);
                const bfloat128 v11 = v_bf16_ld_tnsr_b((int5){4992, r, 0, 0, 0}, qkvg);
                v_bf16_st_tnsr((int5){  0, pos, 0, 0, 0}, v_cache, v00);
                v_bf16_st_tnsr((int5){128, pos, 0, 0, 0}, v_cache, v01);
                v_bf16_st_tnsr((int5){  0, pos, 1, 0, 0}, v_cache, v10);
                v_bf16_st_tnsr((int5){128, pos, 1, 0, 0}, v_cache, v11);
            }
        } else {
            // Single loop handles BOTH V [4608..5119] (if kv_ok) AND Gate [5120..9215] -> 1 site of deinterleave!
            const int c_beg = kv_ok ? 4608 : 5120;
#pragma nounroll
            for (int c = c_beg; c < 9216; c += 128) {
                const float64_pair_t xv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, qkvg));
                const float64 sl0 = v_f32_ld_tnsr_b((int5){c,      0, 0, 0, 0}, sw_lin);
                const float64 sl1 = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, sw_lin);
                float64_pair_t swv = {sl0, sl1};
                if (!sw_int) swv = dm_deinterleave_f32_128(sl0, sl1, shuf_eo, pick_hi);
                float64_pair_t rg = { xv.v1 * (s_row * swv.v1), xv.v2 * (s_row * swv.v2) };
                const bfloat128 bo = v_convert_f32_to_bf16_all_b(rg);
                if (c < 5120) {
                    const int voff = c - 4608;
                    v_bf16_st_tnsr((int5){voff & 128, pos, voff >> 8, 0, 0}, v_cache, bo);
                } else {
                    v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, qkvg, bo);
                }
            }
        }

        // ---- 3. Indexer Q_idx (2 pairs = 4 heads) + K_raw + K_comp 4-tok block pooling ----
        if (do_idx) {
            const bfloat128 kraw_bf = v_bf16_ld_tnsr_b((int5){512, r, 0, 0, 0}, idx_qk);
            if ((unsigned int)pos < (unsigned int)raw_cap) {
                v_bf16_st_tnsr((int5){0, pos, 0, 0, 0}, raw_k_cache, kraw_bf);
            }
            const float64 iqwe = op_we[4], iqwo = op_wo[4];
            const int blk = pos >> 2;
            const int do_comp = ((pos & 3) == 3) && ((unsigned int)blk < (unsigned int)comp_cap);
            const int n_ip = do_comp ? 3 : 2;
#pragma nounroll
            for (int ip = 0; ip < n_ip; ++ip) {
                float64_pair_t pa, pb;
                float64 we, wo, cu_e, cu_o, su_e, su_o;
                if (ip < 2) {
                    const int ci = ip << 8;
                    pa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ci,       r, 0, 0, 0}, idx_qk));
                    pb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){ci + 128, r, 0, 0, 0}, idx_qk));
                    we = iqwe; wo = iqwo;
                    cu_e = c_ev; cu_o = c_od; su_e = s_ev; su_o = s_od;
                } else {
                    float64_pair_t ksum = v_convert_bf16_to_f32_all_b(kraw_bf);
#pragma nounroll
                    for (int j = 1; j <= 3; ++j) {
                        const int p_prev = pos - j;
                        bfloat128 b_prev;
                        if (r >= j && s_i32_ld_g((__global__ int*)gen_addr((int5){r - j, 0, 0, 0, 0}, positions)) == p_prev) {
                            b_prev = v_bf16_ld_tnsr_b((int5){512, r - j, 0, 0, 0}, idx_qk);
                        } else {
                            b_prev = v_bf16_ld_tnsr_b((int5){0, p_prev, 0, 0, 0}, raw_k_cache);
                        }
                        const float64_pair_t pj = v_convert_bf16_to_f32_all_b(b_prev);
                        ksum.v1 += pj.v1;
                        ksum.v2 += pj.v2;
                    }
                    float64_pair_t kavg_raw = { ksum.v1 * 0.25f, ksum.v2 * 0.25f };
                    pa = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(kavg_raw));
                    pb = pa;
                    we = op_we[5]; wo = op_wo[5];
                    int p_first = pos - 3;
                    if ((unsigned int)p_first >= (unsigned int)max_pos) p_first = 0;
                    const float64_pair_t csk = opt_deilv64(v_f32_ld_tnsr_b((int5){0, p_first, 0, 0, 0}, cos_sin_tab), shuf_eo, pick_hi);
                    cu_e = v_f32_mov_dual_group_all_b(csk.v1, DM_ALL_MASK, 0, 0, 2, 3, OPT_ROPE_DG_WR, one);
                    cu_o = v_f32_mov_dual_group_all_b(csk.v2, DM_ALL_MASK, 0, 0, 2, 3, OPT_ROPE_DG_WR, one);
                    su_e = v_f32_mov_dual_group_all_b(csk.v1, DM_ALL_MASK, 1, 1, 2, 3, DM_ALL_DG, csk.v1) * rope_sign_eo;
                    su_o = v_f32_mov_dual_group_all_b(csk.v2, DM_ALL_MASK, 1, 1, 2, 3, DM_ALL_DG, csk.v2) * rope_sign_eo;
                }
                const opt_bf128_pair_t ifin = opt_norm_rope64_d128_x2(
                    pa, pb, we, wo, cu_e, cu_o, su_e, su_o, eps, c4, c2, c1);
                if (ip < 2) {
                    const int ih = ip << 1;
                    v_bf16_st_tnsr((int5){0, ih,     r, 0, 0}, idx_q_out, ifin.a);
                    v_bf16_st_tnsr((int5){0, ih + 1, r, 0, 0}, idx_q_out, ifin.b);
                } else {
                    v_bf16_st_tnsr((int5){0, blk, 0, 0, 0}, comp_k_cache, ifin.a);
                }
            }
        }
    }
}
