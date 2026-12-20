// SPDX-License-Identifier: Apache-2.0
// Prefill-V4 Track A2: 1-Kernel 24-TPC Exact IEEE-FP32 Direct 64x64 Lower-Triangular Solver (`opt_pf_v4_wy_inv64_f32.o`)!
//
// Full FP32 precision 64x64 forward substitution in VLM (inv64_vlm[64] = 16 KiB) with 4-row parallel MACs (0 RAW stalls!).
//   mode == 0 (Chunk-64 WY, work = m32): writes t3=qk_intra_64, t4=inv_A64 (BF16[128, 32, m32]).
//   mode == 1 (Chunk-128 WY, work = m32): solves L00 + L11 + M_mid + qk_intra_128 in ONE launch!
//     Outputs: t3=qk_intra_128, t4=M_L00, t5=M_L11, t6=M_mid (all BF16[128, 128, m32]).
//
// LUT-free (`uses_hw_lut=0`), exact 16H-deduped `Hv/Hk = 2` (`mk = m >> 1`).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64   inv64_vlm[64];   // 16 KiB VLM: FP32 64x64 inverse
__local__ float64   diag_e[16];      //  4 KiB VLM: 4-DG packed diagonal EXP2
__local__ float64   mid_vlm[5];      // 1.25 KiB VLM: hi16, lo16, hi32, lo32, nb
__local__ bfloat128 q11_vlm[32];     //  8 KiB VLM: packed pairs of Q11 rows (mode 1)

#define BCAST_DG0(v) v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, (v))
#define ROT_DG1(v)   v_f32_mov_dual_group_all_b((v), DM_ALL_MASK, 1, 2, 3, 0, DM_ALL_DG, (v))

#define EXP2_NEG_4WAY_FAST(x0, x1, x2, x3, y0, y1, y2, y3) do {                                  \
    const float64 _a0 = v_f32_max_b((x0), -125.0f), _a1 = v_f32_max_b((x1), -125.0f);            \
    const float64 _a2 = v_f32_max_b((x2), -125.0f), _a3 = v_f32_max_b((x3), -125.0f);            \
    const float64 _w0 = v_f32_nearbyint_b(_a0, SW_RD), _w1 = v_f32_nearbyint_b(_a1, SW_RD);      \
    const float64 _w2 = v_f32_nearbyint_b(_a2, SW_RD), _w3 = v_f32_nearbyint_b(_a3, SW_RD);      \
    const float64 _f0 = _a0 - _w0, _f1 = _a1 - _w1, _f2 = _a2 - _w2, _f3 = _a3 - _w3;            \
    const float64 _p0 = (0.33718944f * _f0 + 0.65763628f) * _f0 + 1.00172476f;                   \
    const float64 _p1 = (0.33718944f * _f1 + 0.65763628f) * _f1 + 1.00172476f;                   \
    const float64 _p2 = (0.33718944f * _f2 + 0.65763628f) * _f2 + 1.00172476f;                   \
    const float64 _p3 = (0.33718944f * _f3 + 0.65763628f) * _f3 + 1.00172476f;                   \
    const float64 _r0 = as_float64(as_int64(_p0) + (convert_float64_to_int64(_w0, SW_RZ) << 23));\
    const float64 _r1 = as_float64(as_int64(_p1) + (convert_float64_to_int64(_w1, SW_RZ) << 23));\
    const float64 _r2 = as_float64(as_int64(_p2) + (convert_float64_to_int64(_w2, SW_RZ) << 23));\
    const float64 _r3 = as_float64(as_int64(_p3) + (convert_float64_to_int64(_w3, SW_RZ) << 23));\
    (y0) = v_f32_sel_less_f32_b((x0), -125.0f, 0.0f, _r0);                                       \
    (y1) = v_f32_sel_less_f32_b((x1), -125.0f, 0.0f, _r1);                                       \
    (y2) = v_f32_sel_less_f32_b((x2), -125.0f, 0.0f, _r2);                                       \
    (y3) = v_f32_sel_less_f32_b((x3), -125.0f, 0.0f, _r3);                                       \
} while (0)

static inline float64 bcast_dg_last(float64 v, int dg) {
    const float64 sw = v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    const float64 s = v_f32_shuffle_b(sw, (uchar256)0x87, 0, sw);
    if (dg == 0) return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, s);
    if (dg == 1) return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, s);
    if (dg == 2) return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, s);
    return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, s);
}

static inline float64 bcast_dg_sel(float64 v, int sdg) {
    if (sdg == 0) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, v);
    if (sdg == 1) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, v);
    if (sdg == 2) return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, v);
    return v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, v);
}

#define SOLVE64_F32_COL4(K, SHF) do {                                                             \
    const float64 _iv = inv64_vlm[(K)];                                                           \
    c0 = v_f32_shuffle_b(d0, (SHF), 0, c0);                                                       \
    c1 = v_f32_shuffle_b(d1, (SHF), 0, c1);                                                       \
    c2 = v_f32_shuffle_b(d2, (SHF), 0, c2);                                                       \
    c3 = v_f32_shuffle_b(d3, (SHF), 0, c3);                                                       \
    acc0 = v_f32_mac_b(c0, _iv, acc0);                                                            \
    acc1 = v_f32_mac_b(c1, _iv, acc1);                                                            \
    acc2 = v_f32_mac_b(c2, _iv, acc2);                                                            \
    acc3 = v_f32_mac_b(c3, _iv, acc3);                                                            \
} while (0)

static inline float64 build_decay_row_f32(int dg, uchar256 sr,
                                          float64 hi16_cur, float64 hi32_cur,
                                          float64 lo16, float64 lo32, float64 ed) {
    if (dg == 0) return ed;
    const float64 zero_f = 0.0f;
    if (dg == 1) {
        const float64 f1 = v_f32_shuffle_b(hi16_cur, sr, 0, zero_f);
        return v_f32_mov_dual_group_all_b(ed, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), f1 * lo16);
    }
    if (dg == 2) {
        const float64 f2 = v_f32_shuffle_b(hi32_cur, sr, 0, zero_f);
        return v_f32_mov_dual_group_all_b(ed, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), f2 * lo32);
    }
    const float64 f3_01 = v_f32_shuffle_b(hi32_cur, sr, 0, zero_f);
    const float64 f3_2  = v_f32_shuffle_b(hi16_cur, sr, 0, zero_f);
    float64 e = f3_01 * lo32;
    e = v_f32_mov_dual_group_all_b(f3_2 * lo16, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), e);
    return v_f32_mov_dual_group_all_b(ed, DM_ALL_MASK, 0, 0, 0, 3, MkWrA(0,0,0,3), e);
}

// Solves one 64x64 block in IEEE FP32.
//   emit_kind == 0: Chunk-64 (writes packed pairs to q_out [128,32,m32] & inv_out [128,32,m32])
//   emit_kind == 1: Chunk-128 L00 (writes [Q00|0] to q_out[0..63] & [L00_inv|0] to inv_out[0..63])
//   emit_kind == 2: Chunk-128 L11 (caches Q11 pairs in q11_vlm[0..31] & writes [0|L11_inv] to inv_out[64..127])
static inline void solve_one64_f32(tensor kk_16, tensor qk_16, tensor q_out, tensor inv_out,
                                   float64 gc_vec, float64 nb_vec, int emit_kind, int m, int mk,
                                   int64 lane, float log2e) {
    const float64 zero_f = 0.0f;
    const int64 zi = 0;
    const int c0_off = (emit_kind == 2) ? 64 : 0;

    // 1) Precompute midpoint & diagonal EXP2 (ONLY 5 EXP2_NEG_4WAY calls!)
    const float64 g15 = bcast_dg_last(gc_vec, 0);
    const float64 g31 = bcast_dg_last(gc_vec, 1);
    const float64 g47 = bcast_dg_last(gc_vec, 2);
    float64 m_hi16 = zero_f, m_lo16 = zero_f;
    m_hi16 = v_f32_mov_dual_group_all_b(g15, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,3,0,0), m_hi16);
    m_hi16 = v_f32_mov_dual_group_all_b(g47, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,0,0,3), m_hi16);
    m_lo16 = v_f32_mov_dual_group_all_b(g15, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3,0,0,0), m_lo16);
    m_lo16 = v_f32_mov_dual_group_all_b(g47, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,0,3,0), m_lo16);
    float64 h16, lo16, h32, lo32;
    EXP2_NEG_4WAY_FAST(
        v_f32_min_b(gc_vec - m_hi16, 0.0f) * log2e,
        v_f32_min_b(m_lo16 - gc_vec, 0.0f) * log2e,
        v_f32_min_b(gc_vec - g31,    0.0f) * log2e,
        v_f32_min_b(g31    - gc_vec, 0.0f) * log2e,
        h16, lo16, h32, lo32);
    {
        float64 gc_cur = gc_vec;
        #pragma clang loop unroll(disable)
        for (int hf = 0; hf < 2; ++hf) {
            #pragma clang loop unroll(disable)
            for (int q = 0; q < 2; ++q) {
                const int rb = (hf << 3) + (q << 2);
                float64 g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                g0 = v_f32_shuffle_b(gc_cur, (uchar256)(0x80 | (q << 2)), 0, g0);
                g1 = v_f32_shuffle_b(gc_cur, (uchar256)(0x81 | (q << 2)), 0, g1);
                g2 = v_f32_shuffle_b(gc_cur, (uchar256)(0x82 | (q << 2)), 0, g2);
                g3 = v_f32_shuffle_b(gc_cur, (uchar256)(0x83 | (q << 2)), 0, g3);
                float64 ed0, ed1, ed2, ed3;
                EXP2_NEG_4WAY_FAST(
                    v_f32_min_b(g0 - gc_vec, 0.0f) * log2e,
                    v_f32_min_b(g1 - gc_vec, 0.0f) * log2e,
                    v_f32_min_b(g2 - gc_vec, 0.0f) * log2e,
                    v_f32_min_b(g3 - gc_vec, 0.0f) * log2e,
                    ed0, ed1, ed2, ed3);
                diag_e[rb + 0] = ed0; diag_e[rb + 1] = ed1;
                diag_e[rb + 2] = ed2; diag_e[rb + 3] = ed3;
            }
            gc_cur = v_f32_mov_group_b(gc_cur, DM_ALL_MASK, DM_SWAP_GRP, gc_cur);
        }
    }

    float64 nb = nb_vec;
    #pragma clang loop unroll(disable)
    for (int dg = 0; dg < 4; ++dg) {
        float64 h16_c = BCAST_DG0(h16); h16 = ROT_DG1(h16);
        float64 h32_c = BCAST_DG0(h32); h32 = ROT_DG1(h32);
        float64 nb_c  = BCAST_DG0(nb);  nb  = ROT_DG1(nb);
        #pragma clang loop unroll(disable)
        for (int hf = 0; hf < 2; ++hf) {
            #pragma clang loop unroll(disable)
            for (int q = 0; q < 2; ++q) {
                const int r_in_dg = (hf << 3) + (q << 2);
                const int r_base  = (dg << 4) + r_in_dg;

                // Load 4 rows of kk & qk up-front
                const float64 k0 = v_f32_ld_tnsr_b((int5){c0_off, c0_off + r_base + 0, mk, 0, 0}, kk_16);
                const float64 k1 = v_f32_ld_tnsr_b((int5){c0_off, c0_off + r_base + 1, mk, 0, 0}, kk_16);
                const float64 k2 = v_f32_ld_tnsr_b((int5){c0_off, c0_off + r_base + 2, mk, 0, 0}, kk_16);
                const float64 k3 = v_f32_ld_tnsr_b((int5){c0_off, c0_off + r_base + 3, mk, 0, 0}, kk_16);
                const float64 qr0 = v_f32_ld_tnsr_b((int5){c0_off, c0_off + r_base + 0, mk, 0, 0}, qk_16);
                const float64 qr1 = v_f32_ld_tnsr_b((int5){c0_off, c0_off + r_base + 1, mk, 0, 0}, qk_16);
                const float64 qr2 = v_f32_ld_tnsr_b((int5){c0_off, c0_off + r_base + 2, mk, 0, 0}, qk_16);
                const float64 qr3 = v_f32_ld_tnsr_b((int5){c0_off, c0_off + r_base + 3, mk, 0, 0}, qk_16);

                const uchar256 s0 = (uchar256)(0x80 | (q << 2));
                const uchar256 s1 = (uchar256)(0x81 | (q << 2));
                const uchar256 s2 = (uchar256)(0x82 | (q << 2));
                const uchar256 s3 = (uchar256)(0x83 | (q << 2));
                const float64 e0 = build_decay_row_f32(dg, s0, h16_c, h32_c, lo16, lo32, diag_e[r_in_dg + 0]);
                const float64 e1 = build_decay_row_f32(dg, s1, h16_c, h32_c, lo16, lo32, diag_e[r_in_dg + 1]);
                const float64 e2 = build_decay_row_f32(dg, s2, h16_c, h32_c, lo16, lo32, diag_e[r_in_dg + 2]);
                const float64 e3 = build_decay_row_f32(dg, s3, h16_c, h32_c, lo16, lo32, diag_e[r_in_dg + 3]);

                const float64 a0 = k0 * (v_f32_shuffle_b(nb_c, s0, 0, zero_f) * e0);
                const float64 a1 = k1 * (v_f32_shuffle_b(nb_c, s1, 0, zero_f) * e1);
                const float64 a2 = k2 * (v_f32_shuffle_b(nb_c, s2, 0, zero_f) * e2);
                const float64 a3 = k3 * (v_f32_shuffle_b(nb_c, s3, 0, zero_f) * e3);

                const float64 qv0 = v_f32_sel_leq_i32_b(lane, r_base + 0, qr0 * e0, zero_f);
                const float64 qv1 = v_f32_sel_leq_i32_b(lane, r_base + 1, qr1 * e1, zero_f);
                const float64 qv2 = v_f32_sel_leq_i32_b(lane, r_base + 2, qr2 * e2, zero_f);
                const float64 qv3 = v_f32_sel_leq_i32_b(lane, r_base + 3, qr3 * e3, zero_f);

                // 4-Row Parallel FP32 Forward Substitution (0 RAW stalls!)
                float64 acc0 = v_f32_sel_eq_i32_b(lane, r_base + 0, (float64)1.0f, zero_f);
                float64 acc1 = v_f32_sel_eq_i32_b(lane, r_base + 1, (float64)1.0f, zero_f);
                float64 acc2 = v_f32_sel_eq_i32_b(lane, r_base + 2, (float64)1.0f, zero_f);
                float64 acc3 = v_f32_sel_eq_i32_b(lane, r_base + 3, (float64)1.0f, zero_f);
                float64 c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

                #pragma clang loop unroll(disable)
                for (int sdg = 0; sdg <= dg; ++sdg) {
                    float64 d0 = bcast_dg_sel(a0, sdg);
                    float64 d1 = bcast_dg_sel(a1, sdg);
                    float64 d2 = bcast_dg_sel(a2, sdg);
                    float64 d3 = bcast_dg_sel(a3, sdg);
                    const int k_base = sdg << 4;
                    if (sdg < dg) {
                        #pragma clang loop unroll(disable)
                        for (int k = 0; k < 8; ++k) SOLVE64_F32_COL4(k_base + k, (uchar256)(0x80 | k));
                        d0 = v_f32_mov_group_b(d0, DM_ALL_MASK, DM_SWAP_GRP, d0);
                        d1 = v_f32_mov_group_b(d1, DM_ALL_MASK, DM_SWAP_GRP, d1);
                        d2 = v_f32_mov_group_b(d2, DM_ALL_MASK, DM_SWAP_GRP, d2);
                        d3 = v_f32_mov_group_b(d3, DM_ALL_MASK, DM_SWAP_GRP, d3);
                        #pragma clang loop unroll(disable)
                        for (int k = 0; k < 8; ++k) SOLVE64_F32_COL4(k_base + 8 + k, (uchar256)(0x80 | k));
                    } else {
                        if (r_in_dg > 0) {
                            const int k_lo = (r_in_dg > 8) ? 8 : r_in_dg;
                            #pragma clang loop unroll(disable)
                            for (int k = 0; k < k_lo; ++k) SOLVE64_F32_COL4(k_base + k, (uchar256)(0x80 | k));
                        }
                        if (hf) {
                            d0 = v_f32_mov_group_b(d0, DM_ALL_MASK, DM_SWAP_GRP, d0);
                            d1 = v_f32_mov_group_b(d1, DM_ALL_MASK, DM_SWAP_GRP, d1);
                            d2 = v_f32_mov_group_b(d2, DM_ALL_MASK, DM_SWAP_GRP, d2);
                            d3 = v_f32_mov_group_b(d3, DM_ALL_MASK, DM_SWAP_GRP, d3);
                            if (r_in_dg > 8) {
                                #pragma clang loop unroll(disable)
                                for (int k = 8; k < r_in_dg; ++k) SOLVE64_F32_COL4(k_base + k, (uchar256)(0x80 | (k - 8)));
                            }
                        }
                        inv64_vlm[r_base + 0] = acc0;
                        c1 = v_f32_shuffle_b(d1, s0, 0, c1);
                        c2 = v_f32_shuffle_b(d2, s0, 0, c2);
                        c3 = v_f32_shuffle_b(d3, s0, 0, c3);
                        acc1 = v_f32_mac_b(c1, acc0, acc1);
                        acc2 = v_f32_mac_b(c2, acc0, acc2);
                        acc3 = v_f32_mac_b(c3, acc0, acc3);
                        inv64_vlm[r_base + 1] = acc1;
                        c2 = v_f32_shuffle_b(d2, s1, 0, c2);
                        c3 = v_f32_shuffle_b(d3, s1, 0, c3);
                        acc2 = v_f32_mac_b(c2, acc1, acc2);
                        acc3 = v_f32_mac_b(c3, acc1, acc3);
                        inv64_vlm[r_base + 2] = acc2;
                        c3 = v_f32_shuffle_b(d3, s2, 0, c3);
                        acc3 = v_f32_mac_b(c3, acc2, acc3);
                        inv64_vlm[r_base + 3] = acc3;
                    }
                }

                // Pack ALL 4 Q rows AND ALL 4 Inv rows in ONE fused DM_F32_QUAD_TO_BF16_LINEAR!
                bfloat128 bq01, bq23, bi01, bi23;
                DM_F32_QUAD_TO_BF16_LINEAR(qv0, qv1, qv2, qv3, acc0, acc1, acc2, acc3, bq01, bq23, bi01, bi23);
                if (emit_kind == 0) {
                    const int p0 = r_base >> 1;
                    v_bf16_st_tnsr((int5){0, p0 + 0, m, 0, 0}, q_out,   bq01);
                    v_bf16_st_tnsr((int5){0, p0 + 1, m, 0, 0}, q_out,   bq23);
                    v_bf16_st_tnsr((int5){0, p0 + 0, m, 0, 0}, inv_out, bi01);
                    v_bf16_st_tnsr((int5){0, p0 + 1, m, 0, 0}, inv_out, bi23);
                } else if (emit_kind == 1) {
                    const int64 q0i = as_int64(bq01), q2i = as_int64(bq23);
                    const int64 i0i = as_int64(bi01), i2i = as_int64(bi23);
                    v_bf16_st_tnsr((int5){0, r_base + 0, m, 0, 0}, q_out, as_bfloat128(v_i32_mov_dual_group_all_b(q0i, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi)));
                    v_bf16_st_tnsr((int5){0, r_base + 1, m, 0, 0}, q_out, as_bfloat128(v_i32_mov_dual_group_all_b(q0i, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), zi)));
                    v_bf16_st_tnsr((int5){0, r_base + 2, m, 0, 0}, q_out, as_bfloat128(v_i32_mov_dual_group_all_b(q2i, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi)));
                    v_bf16_st_tnsr((int5){0, r_base + 3, m, 0, 0}, q_out, as_bfloat128(v_i32_mov_dual_group_all_b(q2i, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), zi)));
                    v_bf16_st_tnsr((int5){0, r_base + 0, m, 0, 0}, inv_out, as_bfloat128(v_i32_mov_dual_group_all_b(i0i, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi)));
                    v_bf16_st_tnsr((int5){0, r_base + 1, m, 0, 0}, inv_out, as_bfloat128(v_i32_mov_dual_group_all_b(i0i, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), zi)));
                    v_bf16_st_tnsr((int5){0, r_base + 2, m, 0, 0}, inv_out, as_bfloat128(v_i32_mov_dual_group_all_b(i2i, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi)));
                    v_bf16_st_tnsr((int5){0, r_base + 3, m, 0, 0}, inv_out, as_bfloat128(v_i32_mov_dual_group_all_b(i2i, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), zi)));
                } else {
                    const int p0 = r_base >> 1;
                    q11_vlm[p0 + 0] = bq01;
                    q11_vlm[p0 + 1] = bq23;
                    const int64 i0i = as_int64(bi01), i2i = as_int64(bi23);
                    v_bf16_st_tnsr((int5){0, 64 + r_base + 0, m, 0, 0}, inv_out, as_bfloat128(v_i32_mov_dual_group_all_b(i0i, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), zi)));
                    v_bf16_st_tnsr((int5){0, 64 + r_base + 1, m, 0, 0}, inv_out, as_bfloat128(v_i32_mov_dual_group_all_b(i0i, DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), zi)));
                    v_bf16_st_tnsr((int5){0, 64 + r_base + 2, m, 0, 0}, inv_out, as_bfloat128(v_i32_mov_dual_group_all_b(i2i, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), zi)));
                    v_bf16_st_tnsr((int5){0, 64 + r_base + 3, m, 0, 0}, inv_out, as_bfloat128(v_i32_mov_dual_group_all_b(i2i, DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), zi)));
                }
            }
            h16_c = v_f32_mov_group_b(h16_c, DM_ALL_MASK, DM_SWAP_GRP, h16_c);
            h32_c = v_f32_mov_group_b(h32_c, DM_ALL_MASK, DM_SWAP_GRP, h32_c);
            nb_c  = v_f32_mov_group_b(nb_c,  DM_ALL_MASK, DM_SWAP_GRP, nb_c);
        }
    }
}

void main(tensor t0, tensor t1, tensor t2, tensor t3,
          tensor t4, tensor t5, tensor t6,
          int mode) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int64 lane = (int64)read_lane_id_4b_b();
    const ushort128 lane128_u16 = read_lane_id_2b_b();
    const float log2e = 1.4426950408889634f;

    #pragma clang loop unroll(disable)
    for (int m = start[1]; m < end[1]; ++m) {
        const int mk = m >> 1;
        float64 gc_pair[2], nb_pair[2];
        if (mode == 0) {
            gc_pair[0] = v_f32_ld_tnsr_b((int5){0,  m, 0, 0, 0}, t2);
            nb_pair[0] = -v_f32_ld_tnsr_b((int5){64, m, 0, 0, 0}, t2);
            gc_pair[1] = gc_pair[0]; nb_pair[1] = nb_pair[0];
        } else {
            gc_pair[0] = v_f32_ld_tnsr_b((int5){0,  0, m, 0, 0}, t2);
            nb_pair[0] = -v_f32_ld_tnsr_b((int5){64, 0, m, 0, 0}, t2);
            gc_pair[1] = v_f32_ld_tnsr_b((int5){0,  1, m, 0, 0}, t2);
            nb_pair[1] = -v_f32_ld_tnsr_b((int5){64, 1, m, 0, 0}, t2);
        }

        const int n_h = (mode == 0) ? 1 : 2;
        #pragma clang loop unroll(disable)
        for (int h = 0; h < n_h; ++h) {
            const int ek = (mode == 0) ? 0 : (h + 1);
            solve_one64_f32(t0, t1, t3, (h == 0) ? t4 : t5, gc_pair[h], nb_pair[h], ek, m, mk, lane, log2e);
        }
        if (mode == 0) continue;

        const float64 gc_lo = gc_pair[0], gc_hi = gc_pair[1], nb_hi = nb_pair[1];

        // Identity blocks for M_L00[64..127], M_L11[0..63], M_mid[0..63]
        #pragma clang loop unroll(disable)
        for (int r = 0; r < 64; r += 4) {
            const bfloat128 ilo0 = as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 0), (ushort128)0x3f80u, (ushort128)0u));
            const bfloat128 ilo1 = as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 1), (ushort128)0x3f80u, (ushort128)0u));
            const bfloat128 ilo2 = as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 2), (ushort128)0x3f80u, (ushort128)0u));
            const bfloat128 ilo3 = as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 3), (ushort128)0x3f80u, (ushort128)0u));
            v_bf16_st_tnsr((int5){0, r + 0, m, 0, 0}, t5, ilo0); v_bf16_st_tnsr((int5){0, r + 0, m, 0, 0}, t6, ilo0);
            v_bf16_st_tnsr((int5){0, r + 1, m, 0, 0}, t5, ilo1); v_bf16_st_tnsr((int5){0, r + 1, m, 0, 0}, t6, ilo1);
            v_bf16_st_tnsr((int5){0, r + 2, m, 0, 0}, t5, ilo2); v_bf16_st_tnsr((int5){0, r + 2, m, 0, 0}, t6, ilo2);
            v_bf16_st_tnsr((int5){0, r + 3, m, 0, 0}, t5, ilo3); v_bf16_st_tnsr((int5){0, r + 3, m, 0, 0}, t6, ilo3);
            v_bf16_st_tnsr((int5){0, 64 + r + 0, m, 0, 0}, t4, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 0), (ushort128)0x3f80u, (ushort128)0u)));
            v_bf16_st_tnsr((int5){0, 64 + r + 1, m, 0, 0}, t4, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 1), (ushort128)0x3f80u, (ushort128)0u)));
            v_bf16_st_tnsr((int5){0, 64 + r + 2, m, 0, 0}, t4, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 2), (ushort128)0x3f80u, (ushort128)0u)));
            v_bf16_st_tnsr((int5){0, 64 + r + 3, m, 0, 0}, t4, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 3), (ushort128)0x3f80u, (ushort128)0u)));
        }

        // Bottom-left 64x64 off-diagonal: M_mid[64..127] = [-A10 | I_64] & qk_intra_128[64..127] = [Q10 | Q11]
        const float64 g_mid = bcast_dg_last(gc_lo, 3);
        float64 e_hi, e_lo, d0, d1;
        EXP2_NEG_4WAY_FAST(
            v_f32_min_b(gc_hi - g_mid, 0.0f) * log2e,
            v_f32_min_b(g_mid - gc_lo, 0.0f) * log2e,
            (float64)0.0f, (float64)0.0f,
            e_hi, e_lo, d0, d1);
        (void)d0; (void)d1;
        float64 neg_b_ehi = nb_hi * e_hi;

        #pragma clang loop unroll(disable)
        for (int dg = 0; dg < 4; ++dg) {
            float64 eh_cur = BCAST_DG0(e_hi);      e_hi = ROT_DG1(e_hi);
            float64 nb_cur = BCAST_DG0(neg_b_ehi); neg_b_ehi = ROT_DG1(neg_b_ehi);
            #pragma clang loop unroll(disable)
            for (int hf = 0; hf < 2; ++hf) {
                const int rb = (dg << 4) + (hf << 3);
                #pragma clang loop unroll(disable)
                for (int q = 0; q < 2; ++q) {
                    const int r = rb + (q << 2);
                    const int p0 = r >> 1;
                    const uchar256 s0 = (uchar256)(0x80 | (q << 2));
                    const uchar256 s1 = (uchar256)(0x81 | (q << 2));
                    const uchar256 s2 = (uchar256)(0x82 | (q << 2));
                    const uchar256 s3 = (uchar256)(0x83 | (q << 2));
                    const float64 k0 = v_f32_ld_tnsr_b((int5){0, 64 + r + 0, mk, 0, 0}, t0);
                    const float64 k1 = v_f32_ld_tnsr_b((int5){0, 64 + r + 1, mk, 0, 0}, t0);
                    const float64 k2 = v_f32_ld_tnsr_b((int5){0, 64 + r + 2, mk, 0, 0}, t0);
                    const float64 k3 = v_f32_ld_tnsr_b((int5){0, 64 + r + 3, mk, 0, 0}, t0);
                    const float64 qr0 = v_f32_ld_tnsr_b((int5){0, 64 + r + 0, mk, 0, 0}, t1);
                    const float64 qr1 = v_f32_ld_tnsr_b((int5){0, 64 + r + 1, mk, 0, 0}, t1);
                    const float64 qr2 = v_f32_ld_tnsr_b((int5){0, 64 + r + 2, mk, 0, 0}, t1);
                    const float64 qr3 = v_f32_ld_tnsr_b((int5){0, 64 + r + 3, mk, 0, 0}, t1);
                    float64 eh0 = 0.0f, eh1 = 0.0f, eh2 = 0.0f, eh3 = 0.0f;
                    float64 nb0 = 0.0f, nb1 = 0.0f, nb2 = 0.0f, nb3 = 0.0f;
                    eh0 = v_f32_shuffle_b(eh_cur, s0, 0, eh0); eh1 = v_f32_shuffle_b(eh_cur, s1, 0, eh1);
                    eh2 = v_f32_shuffle_b(eh_cur, s2, 0, eh2); eh3 = v_f32_shuffle_b(eh_cur, s3, 0, eh3);
                    nb0 = v_f32_shuffle_b(nb_cur, s0, 0, nb0); nb1 = v_f32_shuffle_b(nb_cur, s1, 0, nb1);
                    nb2 = v_f32_shuffle_b(nb_cur, s2, 0, nb2); nb3 = v_f32_shuffle_b(nb_cur, s3, 0, nb3);
                    const float64 ma0 = k0 * (nb0 * e_lo), ma1 = k1 * (nb1 * e_lo);
                    const float64 ma2 = k2 * (nb2 * e_lo), ma3 = k3 * (nb3 * e_lo);
                    const float64 qm0 = qr0 * (eh0 * e_lo), qm1 = qr1 * (eh1 * e_lo);
                    const float64 qm2 = qr2 * (eh2 * e_lo), qm3 = qr3 * (eh3 * e_lo);
                    bfloat128 bma01, bma23, bq01, bq23;
                    DM_F32_QUAD_TO_BF16_LINEAR(ma0, ma1, ma2, ma3, qm0, qm1, qm2, qm3, bma01, bma23, bq01, bq23);
                    const int64 m01 = as_int64(bma01), m23 = as_int64(bma23);
                    const int64 q01 = as_int64(bq01),  q23 = as_int64(bq23);
                    const int64 q11_01 = as_int64(q11_vlm[p0 + 0]), q11_23 = as_int64(q11_vlm[p0 + 1]);
                    const int64 id0 = as_int64(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 0), (ushort128)0x3f80u, (ushort128)0u));
                    const int64 id1 = as_int64(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 1), (ushort128)0x3f80u, (ushort128)0u));
                    const int64 id2 = as_int64(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 2), (ushort128)0x3f80u, (ushort128)0u));
                    const int64 id3 = as_int64(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 3), (ushort128)0x3f80u, (ushort128)0u));
                    v_bf16_st_tnsr((int5){0, 64 + r + 0, m, 0, 0}, t6, as_bfloat128(v_i32_mov_dual_group_all_b(m01, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), id0)));
                    v_bf16_st_tnsr((int5){0, 64 + r + 1, m, 0, 0}, t6, as_bfloat128(v_i32_mov_dual_group_all_b(m01, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), id1)));
                    v_bf16_st_tnsr((int5){0, 64 + r + 2, m, 0, 0}, t6, as_bfloat128(v_i32_mov_dual_group_all_b(m23, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), id2)));
                    v_bf16_st_tnsr((int5){0, 64 + r + 3, m, 0, 0}, t6, as_bfloat128(v_i32_mov_dual_group_all_b(m23, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), id3)));
                    v_bf16_st_tnsr((int5){0, 64 + r + 0, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(q11_01, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), q01)));
                    v_bf16_st_tnsr((int5){0, 64 + r + 1, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(q01, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), q11_01)));
                    v_bf16_st_tnsr((int5){0, 64 + r + 2, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(q11_23, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), q23)));
                    v_bf16_st_tnsr((int5){0, 64 + r + 3, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(q23, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), q11_23)));
                }
                eh_cur = v_f32_mov_group_b(eh_cur, DM_ALL_MASK, DM_SWAP_GRP, eh_cur);
                nb_cur = v_f32_mov_group_b(nb_cur, DM_ALL_MASK, DM_SWAP_GRP, nb_cur);
            }
        }
    }
}
