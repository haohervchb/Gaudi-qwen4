// SPDX-License-Identifier: Apache-2.0
// Stage 2 Decode V2 Kernel (P1-T8 + P2):
//   Ultra-Compact (< 12 KiB!) 100% Pure-SIMD 64-Lane Bitonic-Sort Uncapped (count = 1..8) LPT Chunk Builder
//   + Parallel Shared-Expert SwiGLU (`sh_act`) on Cores 1..T!
#pragma clang fp contract(off)

#include "direct_math.h"

static inline float64 lpt2_row_sum(float64 v, uchar256 c4, uchar256 c2, uchar256 c1) {
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v);
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v);
    v += v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    v += v_f32_shuffle_b(v, c4, 0, v);
    v += v_f32_shuffle_b(v, c2, 0, v);
    v += v_f32_shuffle_b(v, c1, 0, v);
    return v;
}

static inline int64 lpt2_row_sum_i32(int64 v, uchar256 c4, uchar256 c2, uchar256 c1) {
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v);
    v += v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v);
    v += v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    v += v_i32_shuffle_b(v, c4, 0, v);
    v += v_i32_shuffle_b(v, c2, 0, v);
    v += v_i32_shuffle_b(v, c1, 0, v);
    return v;
}

static inline int64 lpt2_shr(int64 v, int d, int64 fill, int64 lid, uint64 lid_u) {
    const int64 l16 = lid & 15;
    const uint64 idx_u = (((lid_u - (unsigned int)d) & 7u) | 0x80u) * 0x01010101u;
    const uchar256 shf = *((const uchar256*)&idx_u);
    const int64 g1      = v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    const int64 g1_prev = v_i32_mov_dual_group_all_b(g1, DM_ALL_MASK, 0, 0, 1, 2, DM_ALL_DG, g1);
    const int64 r_g0    = v_i32_shuffle_b(v,       shf, 0, v);
    const int64 r_g1    = v_i32_shuffle_b(g1,      shf, 0, g1);
    const int64 r_prev  = v_i32_shuffle_b(g1_prev, shf, 0, g1_prev);
    int64 res = v_i32_sel_less_i32_b(l16, 8 + d, r_g0, r_g1);
    res = v_i32_sel_less_i32_b(l16, d, r_prev, res);
    res = v_i32_sel_less_i32_b(lid, d, fill, res);
    return res;
}

static inline int64 lpt2_shl(int64 v, int d, int64 fill, int64 lid, uint64 lid_u) {
    const int64 l16 = lid & 15;
    const uint64 idx_u = (((lid_u + (unsigned int)d) & 7u) | 0x80u) * 0x01010101u;
    const uchar256 shf = *((const uchar256*)&idx_u);
    const int64 g1      = v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    const int64 g0_next = v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 2, 3, 3, DM_ALL_DG, v);
    const int64 r_g0    = v_i32_shuffle_b(v,       shf, 0, v);
    const int64 r_g1    = v_i32_shuffle_b(g1,      shf, 0, g1);
    const int64 r_next  = v_i32_shuffle_b(g0_next, shf, 0, g0_next);
    int64 res = v_i32_sel_less_i32_b(l16, 8 - d, r_g0, r_g1);
    res = v_i32_sel_less_i32_b(l16, 16 - d, res, r_next);
    res = v_i32_sel_less_i32_b(lid, 64 - d, res, fill);
    return res;
}

#define LPT2_CSTEP(V, PARTNER, STEP, SIZE) do {                                                \
    const int64 p_ = (PARTNER);                                                                \
    const bool64 hi_ = v_i32_cmp_neq_b(lid & (STEP), (int64)0);                                \
    const bool64 dn_ = ((SIZE) < 64) ? v_i32_cmp_neq_b(lid & (SIZE), (int64)0) : (bool64)0;    \
    const bool64 want_max_ = hi_ ^ dn_;                                                        \
    (V) = v_i32_mov_vb(v_i32_max_b((V), p_), 0, v_i32_min_b((V), p_), want_max_, 0);           \
} while (0)

#define LPT2_S1(V, SZ) LPT2_CSTEP(V, v_i32_shuffle_b(V, c1, 0, V), 1, SZ)
#define LPT2_S2(V, SZ) LPT2_CSTEP(V, v_i32_shuffle_b(V, c2, 0, V), 2, SZ)
#define LPT2_S4(V, SZ) LPT2_CSTEP(V, v_i32_shuffle_b(V, c4, 0, V), 4, SZ)
#define LPT2_S8(V, SZ) LPT2_CSTEP(V, v_i32_mov_group_b(V, DM_ALL_MASK, DM_SWAP_GRP, V), 8, SZ)
#define LPT2_S16(V, SZ) LPT2_CSTEP(V, v_i32_mov_dual_group_all_b(V, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, V), 16, SZ)
#define LPT2_S32(V, SZ) LPT2_CSTEP(V, v_i32_mov_dual_group_all_b(V, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, V), 32, SZ)

// Single-instance bitonic64 inside 4-pass state machine -> keeps .text < 12 KiB (zero L1I miss!)
static inline int64 lpt2_bitonic64_once(int64 v, int64 lid, uchar256 c4, uchar256 c2, uchar256 c1) {
    LPT2_S1(v, 2);
    LPT2_S2(v, 4);  LPT2_S1(v, 4);
    LPT2_S4(v, 8);  LPT2_S2(v, 8);  LPT2_S1(v, 8);
    LPT2_S8(v, 16); LPT2_S4(v, 16); LPT2_S2(v, 16); LPT2_S1(v, 16);
    LPT2_S16(v, 32); LPT2_S8(v, 32); LPT2_S4(v, 32); LPT2_S2(v, 32); LPT2_S1(v, 32);
    LPT2_S32(v, 64); LPT2_S16(v, 64); LPT2_S8(v, 64); LPT2_S4(v, 64); LPT2_S2(v, 64); LPT2_S1(v, 64);
    return v;
}

static inline void lpt2_shared_tok(tensor x, tensor sh_gate_w, tensor sh_gu,
                                   tensor u_s, tensor sh_w13_sint, tensor sh_act,
                                   int tok, int descale_sh,
                                   uchar256 c4, uchar256 c2, uchar256 c1) {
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
    const float64 gate_sc = dm_sigmoid_f32(lpt2_row_sum((acc0 + acc1) + (acc2 + acc3), c4, c2, c1));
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

void main(tensor topk_ids, tensor x, tensor sh_gate_w, tensor sh_gu,
          tensor u_s, tensor sh_w13_sint,
          tensor slot_rank, tensor src_rows, tensor chunks, tensor sh_act,
          int T, int flags, int max_chunk_srf) {
    const int tid = get_index_space_offset()[1];
    const uint64 lid_u = read_lane_id_4b_b();
    const int64 lid = (int64)lid_u;
    const uint64 l8   = lid_u & 7u;
    const uint64 gbit = (lid_u & 8u) << 2;  // bit 5 (0x20) selects Group 1 in Gaudi2 v_i32_shuffle_b!
    const uint64 c4u = ((l8 ^ 4u) | gbit | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | gbit | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | gbit | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4u);
    const uchar256 c2 = *((const uchar256*)&c2u);
    const uchar256 c1 = *((const uchar256*)&c1u);

    const int do_shared  = flags & 1;
    const int descale_sh = (flags >> 1) & 1;
    const int skip_route = (flags >> 2) & 1;

    if (skip_route || tid > 0) {
        const int tok = skip_route ? tid : (tid - 1);
        if (do_shared && tok >= 0 && tok < T) {
            lpt2_shared_tok(x, sh_gate_w, sh_gu, u_s, sh_w13_sint, sh_act, tok, descale_sh, c4, c2, c1);
        }
        return;
    }

    const int S = T << 3;
    const int64 rt_v = (S >= 64)
        ? v_i32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, topk_ids)
        : v_i32_ld_tnsr_partial_b((int5){0, 0, 0, 0, 0}, topk_ids, S - 1, 0, 0, (int64)0);

    int64 sv = v_i32_sel_less_i32_b(lid, S, ((rt_v & 255) << 6) | lid, ((int64)256 << 6) | lid);
    int64 k2_saved = 0, n_chunks_v = 0;

    // 4 passes share ONE single copy of bitonic64 (~10 KiB .text instead of 32 KiB!)
#pragma clang loop unroll(disable)
    for (int pass = 0; pass < 4; ++pass) {
        sv = lpt2_bitonic64_once(sv, lid, c4, c2, c1);
        if (pass == 0) {
            // Pass 0 done: grouped by (eid, orig_idx) -> compute run length cnt in 1..8 -> prepare LPT sort!
            const int64 e1 = sv >> 6;
            const int64 o1 = sv & 63;
            int64 lo_i = lid, hi_i = lid;
            const int64 pe1 = lpt2_shr(e1, 1, (int64)-1, lid, lid_u);
            lo_i = v_i32_mov_vb(lpt2_shr(lo_i, 1, lo_i, lid, lid_u), 0, lo_i, v_i32_cmp_eq_b(pe1, e1), 0);
            const int64 pe2 = lpt2_shr(e1, 2, (int64)-1, lid, lid_u);
            lo_i = v_i32_mov_vb(lpt2_shr(lo_i, 2, lo_i, lid, lid_u), 0, lo_i, v_i32_cmp_eq_b(pe2, e1), 0);
            const int64 pe4 = lpt2_shr(e1, 4, (int64)-1, lid, lid_u);
            lo_i = v_i32_mov_vb(lpt2_shr(lo_i, 4, lo_i, lid, lid_u), 0, lo_i, v_i32_cmp_eq_b(pe4, e1), 0);

            const int64 ne1 = lpt2_shl(e1, 1, (int64)-1, lid, lid_u);
            hi_i = v_i32_mov_vb(lpt2_shl(hi_i, 1, hi_i, lid, lid_u), 0, hi_i, v_i32_cmp_eq_b(ne1, e1), 0);
            const int64 ne2 = lpt2_shl(e1, 2, (int64)-1, lid, lid_u);
            hi_i = v_i32_mov_vb(lpt2_shl(hi_i, 2, hi_i, lid, lid_u), 0, hi_i, v_i32_cmp_eq_b(ne2, e1), 0);
            const int64 ne4 = lpt2_shl(e1, 4, (int64)-1, lid, lid_u);
            hi_i = v_i32_mov_vb(lpt2_shl(hi_i, 4, hi_i, lid, lid_u), 0, hi_i, v_i32_cmp_eq_b(ne4, e1), 0);

            const int64 pos_in_run = lid - lo_i;
            int64 sub_id, sub_lo, sub_hi;
            if (max_chunk_srf == 3) {
                sub_id = v_i32_sel_geq_i32_b(pos_in_run, (int64)6, (int64)2,
                         v_i32_sel_geq_i32_b(pos_in_run, (int64)3, (int64)1, (int64)0));
                sub_lo = lo_i + sub_id + (sub_id << 1);
                sub_hi = v_i32_min_b(hi_i, sub_lo + 2);
            } else {
                const int mc = (max_chunk_srf == 2 || max_chunk_srf == 4) ? max_chunk_srf : 8;
                const int sh = (mc == 2) ? 1 : ((mc == 4) ? 2 : 3);
                sub_id = pos_in_run >> sh;
                sub_lo = lo_i + (sub_id << sh);
                sub_hi = v_i32_min_b(hi_i, sub_lo + (mc - 1));
            }
            const int64 cnt1   = sub_hi - sub_lo + 1;
            const int64 e_sub  = (e1 << 2) | (sub_id & 3);
            sv = v_i32_sel_less_i32_b(lid, S, (((int64)8 - cnt1) << 16) | (e_sub << 6) | o1, ((int64)9 << 16) | lid);
        } else if (pass == 1) {
            // Pass 1 done: exact descending LPT order -> emit src_rows, prepare invert sort for slot_rank!
            k2_saved = sv;
            const int64 o2 = sv & 63;
            v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, src_rows, o2 >> 3, S - 1, 0);
            sv = v_i32_sel_less_i32_b(lid, S, (o2 << 6) | lid, ((int64)64 << 6) | lid);
        } else if (pass == 2) {
            // Pass 2 done: emit slot_rank, prepare chunk compaction sort!
            v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, slot_rank, sv & 63, S - 1, 0);
            const int64 es2   = (k2_saved >> 6) & 1023;
            const int64 e2    = es2 >> 2;
            const int64 cnt2  = (int64)8 - ((k2_saved >> 16) & 15);
            const int64 es_pr = lpt2_shr(es2, 1, (int64)-1, lid, lid_u);
            const bool64 is_start = v_i32_cmp_less_b(lid, S) & (v_i32_cmp_eq_b(lid, (int64)0) | v_i32_cmp_neq_b(es2, es_pr));
            n_chunks_v = lpt2_row_sum_i32(v_i32_mov_vb((int64)1, 0, (int64)0, is_start, 0), c4, c2, c1);
            sv = v_i32_mov_vb((lid << 16) | (cnt2 << 8) | e2, 0, (int64)0x7fffffff, is_start, 0);
        } else {
            // Pass 3 done: emit chunks[0..n_chunks]!
            const int64 desc_v = (((sv >> 8) & 15) << 24) | (((sv >> 16) & 63) << 8) | (sv & 255);
            const int64 ch_lo = v_i32_sel_eq_i32_b(lid, (int64)0, n_chunks_v, lpt2_shr(desc_v, 1, (int64)0, lid, lid_u));
            v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, chunks, ch_lo, (S < 64) ? S : 63, 0);
            if (S == 64) {
                const int64 d_g1 = v_i32_mov_group_b(desc_v, DM_ALL_MASK, DM_SWAP_GRP, desc_v);
                const int64 d_dg3 = v_i32_mov_dual_group_all_b(d_g1, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, d_g1);
                const int64 d63 = v_i32_shuffle_b(d_dg3, (uchar256)0x87u, 0, d_dg3);
                v_i32_st_tnsr_partial((int5){64, 0, 0, 0, 0}, chunks, d63, 0, 0);
            }
        }
    }
}
