// SPDX-License-Identifier: Apache-2.0
// Prefill v5 Direct-SCAL Gaudi2 TPC-C Kernel:
//   Zero-Spill Latency-Hidden 24-Core-Balanced (64 x 2-Row) G=1 Direct PV Finalize + Inline 0..3 Tail Merge
//   (`opt_pf_v5_qsa_g1_pv.o`).
//
// Upgrades:
//   - 64 x 2-row work items -> max 3 pairs/core across 24 TPC cores (-25% vs 32 x 4-row).
//   - Prefetches `k_cache`/`v_cache` tail + `qkvg` gate up front AND overlaps `qkvg` HBM loads with `dm_rcp`!
//   - Computes tail `QK` dot in compact BF16->F32 (no 8-reg `float256` live explosion -> ZERO VLM spills!).
//
// Tensors (9, dim 0 fastest):
//   0 pv_in    F32  [256, 128]
//   1 m_in     F32  [64, 64]
//   2 l_in     F32  [64, 64]
//   3 s_Q      F8   [256, 8, 16]
//   4 k_cache  F8   [256, kv_cap, 2]
//   5 v_cache  F8   [256, kv_cap, 2]
//   6 pos      I32  [T]
//   7 qkvg     BF16 [9216, T]
//   8 out_bf16 BF16 [4096, T]
// Scalar SRFs (3):
//   S0 float scale (0.0625f)
//   S1 int   tok0
//   S2 int   flags (bit 0: apply_gate; bit 1: do_inv_d)
// Index space: dim 1 = g2 in [0 .. 64) -> add_tpc(..., 64, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define G1PV_SIGMOID4_BF16_FAST(x0, x1, x2, x3, o0, o1, o2, o3) do {                                   \
    const bfloat128 _cmin = (bfloat128)(-80.0f), _cmax = (bfloat128)80.0f;                             \
    const bfloat128 _cm128 = (bfloat128)(-184.664965f);                                                \
    const bfloat128 _c1   = (bfloat128)1.0f, _c2 = (bfloat128)2.0f;                                    \
    const short128 _cbias = (short128)0x3f7a, _cmag = (short128)0x7ef0;                                \
    bfloat128 _z0 = v_bf16_min_b(v_bf16_max_b((x0), _cmin), _cmax);                                    \
    bfloat128 _z1 = v_bf16_min_b(v_bf16_max_b((x1), _cmin), _cmax);                                    \
    bfloat128 _z2 = v_bf16_min_b(v_bf16_max_b((x2), _cmin), _cmax);                                    \
    bfloat128 _z3 = v_bf16_min_b(v_bf16_max_b((x3), _cmin), _cmax);                                    \
    short128 _e0 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z0, _cm128), SW_RHNE) + _cbias;               \
    short128 _e1 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z1, _cm128), SW_RHNE) + _cbias;               \
    short128 _e2 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z2, _cm128), SW_RHNE) + _cbias;               \
    short128 _e3 = v_convert_bf16_to_i16_b(v_bf16_mul_b(_z3, _cm128), SW_RHNE) + _cbias;               \
    bfloat128 _d0 = v_bf16_add_b(_c1, *((const bfloat128*)&_e0));                                      \
    bfloat128 _d1 = v_bf16_add_b(_c1, *((const bfloat128*)&_e1));                                      \
    bfloat128 _d2 = v_bf16_add_b(_c1, *((const bfloat128*)&_e2));                                      \
    bfloat128 _d3 = v_bf16_add_b(_c1, *((const bfloat128*)&_e3));                                      \
    short128 _r0i = _cmag - *((const short128*)&_d0);                                                  \
    short128 _r1i = _cmag - *((const short128*)&_d1);                                                  \
    short128 _r2i = _cmag - *((const short128*)&_d2);                                                  \
    short128 _r3i = _cmag - *((const short128*)&_d3);                                                  \
    bfloat128 _r0 = *((const bfloat128*)&_r0i), _r1 = *((const bfloat128*)&_r1i);                      \
    bfloat128 _r2 = *((const bfloat128*)&_r2i), _r3 = *((const bfloat128*)&_r3i);                      \
    (o0) = v_bf16_mul_b(_r0, v_bf16_mac_b(_d0, _r0, _c2, SW_NEG));                                     \
    (o1) = v_bf16_mul_b(_r1, v_bf16_mac_b(_d1, _r1, _c2, SW_NEG));                                     \
    (o2) = v_bf16_mul_b(_r2, v_bf16_mac_b(_d2, _r2, _c2, SW_NEG));                                     \
    (o3) = v_bf16_mul_b(_r3, v_bf16_mac_b(_d3, _r3, _c2, SW_NEG));                                     \
} while (0)

#define G1PV_SUM2(A, B, C4, C2, C1) do {                                                               \
    float64 _ta = v_f32_mov_dual_group_all_b((A), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (A));            \
    float64 _tb = v_f32_mov_dual_group_all_b((B), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (B));            \
    (A) += _ta; (B) += _tb;                                                                            \
    _ta = v_f32_mov_dual_group_all_b((A), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (A));                    \
    _tb = v_f32_mov_dual_group_all_b((B), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (B));                    \
    (A) += _ta; (B) += _tb;                                                                            \
    _ta = v_f32_mov_group_b((A), DM_ALL_MASK, DM_SWAP_GRP, (A));                                       \
    _tb = v_f32_mov_group_b((B), DM_ALL_MASK, DM_SWAP_GRP, (B));                                       \
    (A) += _ta; (B) += _tb;                                                                            \
    _ta = v_f32_shuffle_b((A), (C4), 0, (A)); _tb = v_f32_shuffle_b((B), (C4), 0, (B));                \
    (A) += _ta; (B) += _tb;                                                                            \
    _ta = v_f32_shuffle_b((A), (C2), 0, (A)); _tb = v_f32_shuffle_b((B), (C2), 0, (B));                \
    (A) += _ta; (B) += _tb;                                                                            \
    _ta = v_f32_shuffle_b((A), (C1), 0, (A)); _tb = v_f32_shuffle_b((B), (C1), 0, (B));                \
    (A) += _ta; (B) += _tb;                                                                            \
} while (0)

#define G1PV_EXP2_2(XA, XB, OA, OB) do {                                                               \
    const float64 _ta  = v_f32_max_b((XA) + (float64)127.0f, 0.0f);                                    \
    const float64 _tb  = v_f32_max_b((XB) + (float64)127.0f, 0.0f);                                    \
    const int64   _na  = v_convert_f32_to_i32_b(_ta, SW_RHNE);                                         \
    const int64   _nb  = v_convert_f32_to_i32_b(_tb, SW_RHNE);                                         \
    const float64 _fa  = _ta - v_convert_i32_to_f32_b(_na, 0);                                         \
    const float64 _fb  = _tb - v_convert_i32_to_f32_b(_nb, 0);                                         \
    const float64 _f2a = _fa * _fa, _f2b = _fb * _fb;                                                  \
    const float64 _q0a = v_f32_mac_b(_fa, 0.693147182f, (float64)1.0f);                                \
    const float64 _q0b = v_f32_mac_b(_fb, 0.693147182f, (float64)1.0f);                                \
    const float64 _q1a = v_f32_mac_b(_fa, 0.0555041086f, (float64)0.240226507f);                       \
    const float64 _q1b = v_f32_mac_b(_fb, 0.0555041086f, (float64)0.240226507f);                       \
    (OA) = v_f32_mac_b(v_f32_mac_b(_f2a, 0.0096181291f, _q1a), _f2a, _q0a) * as_float64(_na << 23);    \
    (OB) = v_f32_mac_b(v_f32_mac_b(_f2b, 0.0096181291f, _q1b), _f2b, _q0b) * as_float64(_nb << 23);    \
} while (0)

void main(tensor pv_in, tensor m_in, tensor l_in, tensor s_Q,
          tensor k_cache, tensor v_cache, tensor pos, tensor qkvg, tensor out_bf16,
          float scale, int tok0, int flags) {
    if (flags & 2) {
        cache_invalidate(SW_D);
    }

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int apply_gate = flags & 1;
    const int T_chunk    = get_dim_size(out_bf16, 1);
    const float kl_s     = scale * 1.44269504088896341f;

    const uint64 lid32  = read_lane_id_4b_b();
    const uint64 lanes8 = lid32 & 7u;
    const uint64 c4_u = ((lanes8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lanes8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lanes8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4_u);
    const uchar256 c2 = *((const uchar256*)&c2_u);
    const uchar256 c1 = *((const uchar256*)&c1_u);

    const uchar256 b_l0 = (unsigned char)0x80u;
    const uchar256 b_l1 = (unsigned char)0x81u;

    #pragma clang loop unroll(disable)
    for (int g = start[1]; g < end[1]; ++g) {
        const int ra   = g << 1, rb = ra + 1;
        const int bi   = g >> 2;
        const int kh   = bi & 1;
        const int h0   = (g & 3) << 1;
        const int tok  = tok0 + (g >> 3);
        if ((unsigned int)tok >= (unsigned int)T_chunk) continue;

        const int p_tok    = s_i32_ld_g((__global__ int*)gen_addr((int5){tok, 0, 0, 0, 0}, pos));
        const int tail_cnt = (p_tok >= 0) ? ((p_tok + 1) & 3) : 0;
        const int t_tail0  = (p_tok + 1) & ~3;
        const int cola     = (kh << 11) + (h0 << 8);
        const int colb     = cola + 256;

        // Prefetch qkvg gate lines immediately (256B = 4x64B per head -> 2 lines per 128-bf16 vec!)
        if (apply_gate) {
            prefetch((__global__ void*)gen_addr((int5){5120 + cola +   0, tok, 0, 0, 0}, qkvg));
            prefetch((__global__ void*)gen_addr((int5){5120 + cola + 128, tok, 0, 0, 0}, qkvg));
            prefetch((__global__ void*)gen_addr((int5){5120 + colb +   0, tok, 0, 0, 0}, qkvg));
            prefetch((__global__ void*)gen_addr((int5){5120 + colb + 128, tok, 0, 0, 0}, qkvg));
        }

        const float64 m_vec = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, m_in);
        const float64 l_vec = v_f32_ld_tnsr_b((int5){0, g, 0, 0, 0}, l_in);
        float64 ma = v_f32_shuffle_b(m_vec, b_l0, 0, m_vec);
        float64 mb = v_f32_shuffle_b(m_vec, b_l1, 0, m_vec);
        float64 la = v_f32_shuffle_b(l_vec, b_l0, 0, l_vec);
        float64 lb = v_f32_shuffle_b(l_vec, b_l1, 0, l_vec);

        float64 oa0 = v_f32_ld_tnsr_b((int5){  0, ra, 0, 0, 0}, pv_in);
        float64 oa1 = v_f32_ld_tnsr_b((int5){ 64, ra, 0, 0, 0}, pv_in);
        float64 oa2 = v_f32_ld_tnsr_b((int5){128, ra, 0, 0, 0}, pv_in);
        float64 oa3 = v_f32_ld_tnsr_b((int5){192, ra, 0, 0, 0}, pv_in);
        float64 ob0 = v_f32_ld_tnsr_b((int5){  0, rb, 0, 0, 0}, pv_in);
        float64 ob1 = v_f32_ld_tnsr_b((int5){ 64, rb, 0, 0, 0}, pv_in);
        float64 ob2 = v_f32_ld_tnsr_b((int5){128, rb, 0, 0, 0}, pv_in);
        float64 ob3 = v_f32_ld_tnsr_b((int5){192, rb, 0, 0, 0}, pv_in);

        if (tail_cnt > 0) {
            const minifloat256 qa_f8 = v_f8_ld_tnsr_b((int5){0, h0 + 0, bi, 0, 0}, s_Q);
            const minifloat256 qb_f8 = v_f8_ld_tnsr_b((int5){0, h0 + 1, bi, 0, 0}, s_Q);
            #pragma clang loop unroll(disable)
            for (int j = 0; j < tail_cnt; ++j) {
                // Issue both K & V HBM loads together, convert via compact BF16 (half VRF pressure!)
                const minifloat256 kf = v_f8_ld_tnsr_b((int5){0, t_tail0 + j, kh, 0, 0}, k_cache);
                const minifloat256 vf = v_f8_ld_tnsr_b((int5){0, t_tail0 + j, kh, 0, 0}, v_cache);
                const bfloat256 kb = convert_minifloat256_to_bfloat256(kf, 0);
                const bfloat256 qab = convert_minifloat256_to_bfloat256(qa_f8, 0);
                const bfloat128 pa = v_bf16_add_b(v_bf16_mul_b(qab.v1, kb.v1), v_bf16_mul_b(qab.v2, kb.v2));
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(pa);
                float64 da = fa.v1 + fa.v2;
                const bfloat256 qbb = convert_minifloat256_to_bfloat256(qb_f8, 0);
                const bfloat128 pb = v_bf16_add_b(v_bf16_mul_b(qbb.v1, kb.v1), v_bf16_mul_b(qbb.v2, kb.v2));
                const float64_pair_t fb = v_convert_bf16_to_f32_all_b(pb);
                float64 db = fb.v1 + fb.v2;
                G1PV_SUM2(da, db, c4, c2, c1);

                const float64 ma_n = v_f32_max_b(ma, da);
                const float64 mb_n = v_f32_max_b(mb, db);
                float64 ala, alb, ea, eb;
                G1PV_EXP2_2((ma - ma_n) * kl_s, (mb - mb_n) * kl_s, ala, alb);
                G1PV_EXP2_2((da - ma_n) * kl_s, (db - mb_n) * kl_s, ea, eb);
                const float64 wa = (float64)128.0f * ea, wb = (float64)128.0f * eb;

                const bfloat256 vb = convert_minifloat256_to_bfloat256(vf, SW_LINEAR);
                const float128 va = convert_bfloat128_to_float128(vb.v1, SW_LINEAR);
                const float128 vc = convert_bfloat128_to_float128(vb.v2, SW_LINEAR);
                oa0 = v_f32_mac_b(va.v1, wa, oa0 * ala); oa1 = v_f32_mac_b(va.v2, wa, oa1 * ala);
                oa2 = v_f32_mac_b(vc.v1, wa, oa2 * ala); oa3 = v_f32_mac_b(vc.v2, wa, oa3 * ala);
                ob0 = v_f32_mac_b(va.v1, wb, ob0 * alb); ob1 = v_f32_mac_b(va.v2, wb, ob1 * alb);
                ob2 = v_f32_mac_b(vc.v1, wb, ob2 * alb); ob3 = v_f32_mac_b(vc.v2, wb, ob3 * alb);
                la = la * ala + wa; lb = lb * alb + wb;
                ma = ma_n; mb = mb_n;
            }
        }

        // Issue qkvg gate HBM loads BEFORE dm_rcp + F32->BF16 so HBM latency hides behind compute!
        bfloat128 ga0 = (bfloat128)0, ga1 = (bfloat128)0, gb0 = (bfloat128)0, gb1 = (bfloat128)0;
        if (apply_gate) {
            ga0 = v_bf16_ld_tnsr_b((int5){5120 + cola +   0, tok, 0, 0, 0}, qkvg);
            ga1 = v_bf16_ld_tnsr_b((int5){5120 + cola + 128, tok, 0, 0, 0}, qkvg);
            gb0 = v_bf16_ld_tnsr_b((int5){5120 + colb +   0, tok, 0, 0, 0}, qkvg);
            gb1 = v_bf16_ld_tnsr_b((int5){5120 + colb + 128, tok, 0, 0, 0}, qkvg);
        }

        const float64 ila = dm_rcp(v_f32_max_b(la, 1.0e-30f));
        const float64 ilb = dm_rcp(v_f32_max_b(lb, 1.0e-30f));
        oa0 *= ila; oa1 *= ila; oa2 *= ila; oa3 *= ila;
        ob0 *= ilb; ob1 *= ilb; ob2 *= ilb; ob3 *= ilb;

        bfloat128 ba0, ba1, bb0, bb1;
        DM_F32_QUAD_TO_BF16_LINEAR(oa0, oa1, oa2, oa3, ob0, ob1, ob2, ob3, ba0, ba1, bb0, bb1);
        if (apply_gate) {
            bfloat128 sga0, sga1, sgb0, sgb1;
            G1PV_SIGMOID4_BF16_FAST(ga0, ga1, gb0, gb1, sga0, sga1, sgb0, sgb1);
            ba0 = v_bf16_mul_b(ba0, sga0); ba1 = v_bf16_mul_b(ba1, sga1);
            bb0 = v_bf16_mul_b(bb0, sgb0); bb1 = v_bf16_mul_b(bb1, sgb1);
        }
        v_bf16_st_tnsr((int5){cola +   0, tok, 0, 0, 0}, out_bf16, ba0);
        v_bf16_st_tnsr((int5){cola + 128, tok, 0, 0, 0}, out_bf16, ba1);
        v_bf16_st_tnsr((int5){colb +   0, tok, 0, 0, 0}, out_bf16, bb0);
        v_bf16_st_tnsr((int5){colb + 128, tok, 0, 0, 0}, out_bf16, bb1);
    }
}
