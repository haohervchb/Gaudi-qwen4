// SPDX-License-Identifier: Apache-2.0
// Prefill-V4 Track A2: 1-Kernel 24-TPC 2x-Packed BF16 Direct 64x64 Lower-Triangular Solver (`opt_pf_v4_wy_inv64_bf16.o`)!
//
// Solves TWO 64x64 unit-lower-triangular systems (I + L) X = I simultaneously in a SINGLE bfloat128 register
// (lanes 0..63 = Matrix A, lanes 64..127 = Matrix B) using Gaudi2 64-byte dual-group v_u8_shuffle_b!
//
// Modes:
//   mode == 0 (Chunk-64 WY):
//     work = m32 / 2; item solves head m0=2*item (lanes 0..63) & head m1=2*item+1 (lanes 64..127), sharing mk=item!
//     Outputs: t3 = qk_intra_64 BF16[128, 32, m32], t4 = inv_A64 BF16[128, 32, m32]. (ZERO MME inv stages!)
//   mode == 1 (Chunk-128 WY):
//     work = m32; item m solves L00 (rows 0..63, lanes 0..63) & L11 (rows 64..127, lanes 64..127) simultaneously,
//     AND builds M_mid ([I|0; -A10|I]) & qk_intra_128 ([Q00|0; Q10|Q11]) in ONE single TPC launch!
//     Eliminates 7 serial stages & 7 barriers (inv0, m16a, m16b, inv1, p32, m32a, m32b, p128 -> 1 kernel!).
//     Outputs: t3 = qk_intra_128, t4 = M_L00, t5 = M_L11, t6 = M_mid (all BF16[128, 128, m32]).
//
// LUT-free (`uses_hw_lut=0`), exact 16H-deduped `Hv/Hk = 2` (`mk = m >> 1`).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 inv_vlm[64];     // 16 KiB VLM: 64 rows x [A_inv(0..63) | B_inv(64..127)]
__local__ uchar256  sh_tbl[32];      //  8 KiB VLM: precomputed 64B-DG broadcast masks for k=0..31!
__local__ float64   diag_e0[16];     //  4 KiB VLM: 4-DG packed diagonal EXP2 for Matrix A
__local__ float64   diag_e1[16];     //  4 KiB VLM: 4-DG packed diagonal EXP2 for Matrix B
__local__ float64   mid_vlm[10];     // 2.5 KiB VLM: [0..4]=A(hi16,lo16,hi32,lo32,nb), [5..9]=B(...)
__local__ bfloat128 q_row_vlm[64];   // 16 KiB VLM: mode 1 caches Q11 rows (lanes 64..127) -> 0 SRAM RMW!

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

static inline void precompute_decay64(float64 gc_vec, float64 nb_vec, int is_b, float log2e) {
    const float64 zero_f = 0.0f;
    const float64 g15 = bcast_dg_last(gc_vec, 0);
    const float64 g31 = bcast_dg_last(gc_vec, 1);
    const float64 g47 = bcast_dg_last(gc_vec, 2);
    float64 m_hi16 = zero_f;
    m_hi16 = v_f32_mov_dual_group_all_b(g15, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,3,0,0), m_hi16);
    m_hi16 = v_f32_mov_dual_group_all_b(g47, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,0,0,3), m_hi16);
    float64 m_lo16 = zero_f;
    m_lo16 = v_f32_mov_dual_group_all_b(g15, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3,0,0,0), m_lo16);
    m_lo16 = v_f32_mov_dual_group_all_b(g47, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,0,3,0), m_lo16);
    float64 e_hi16, e_lo16, e_hi32, e_lo32;
    EXP2_NEG_4WAY_FAST(
        v_f32_min_b(gc_vec - m_hi16, 0.0f) * log2e,
        v_f32_min_b(m_lo16 - gc_vec, 0.0f) * log2e,
        v_f32_min_b(gc_vec - g31,    0.0f) * log2e,
        v_f32_min_b(g31    - gc_vec, 0.0f) * log2e,
        e_hi16, e_lo16, e_hi32, e_lo32);
    const int base = is_b ? 5 : 0;
    mid_vlm[base + 0] = e_hi16;
    mid_vlm[base + 1] = e_lo16;
    mid_vlm[base + 2] = e_hi32;
    mid_vlm[base + 3] = e_lo32;
    mid_vlm[base + 4] = nb_vec;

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
            if (!is_b) {
                diag_e0[rb + 0] = ed0; diag_e0[rb + 1] = ed1;
                diag_e0[rb + 2] = ed2; diag_e0[rb + 3] = ed3;
            } else {
                diag_e1[rb + 0] = ed0; diag_e1[rb + 1] = ed1;
                diag_e1[rb + 2] = ed2; diag_e1[rb + 3] = ed3;
            }
        }
        gc_cur = v_f32_mov_group_b(gc_cur, DM_ALL_MASK, DM_SWAP_GRP, gc_cur);
    }
}

static inline float64 build_decay_row(int dg, int r_in_dg, uchar256 sr,
                                      float64 hi16_cur, float64 hi32_cur,
                                      float64 lo16, float64 lo32, float64 ed) {
    if (dg == 0) return ed;
    const float64 zero_f = 0.0f;
    if (dg == 1) {
        const float64 f1 = v_f32_shuffle_b(hi16_cur, sr, 0, zero_f);
        float64 e = f1 * lo16;
        return v_f32_mov_dual_group_all_b(ed, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), e);
    }
    if (dg == 2) {
        const float64 f2 = v_f32_shuffle_b(hi32_cur, sr, 0, zero_f);
        float64 e = f2 * lo32;
        return v_f32_mov_dual_group_all_b(ed, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), e);
    }
    const float64 f3_01 = v_f32_shuffle_b(hi32_cur, sr, 0, zero_f);
    const float64 f3_2  = v_f32_shuffle_b(hi16_cur, sr, 0, zero_f);
    float64 e = f3_01 * lo32;
    e = v_f32_mov_dual_group_all_b(f3_2 * lo16, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), e);
    return v_f32_mov_dual_group_all_b(ed, DM_ALL_MASK, 0, 0, 0, 3, MkWrA(0,0,0,3), e);
}

// Broadcast BF16 lane `k_in_dg` (0..31) within each 64-byte dual-group simultaneously using VLM sh_tbl!
#define SHUF_BF16(X, SH) (*((const bfloat128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(X)), (SH), 0, z_u8)}))

#define SOLVE64_BF16_COL4_PAIR(K_ABS, K32, D0, D1, D2, D3) do {                                   \
    const bfloat128 _iv0 = inv_vlm[(K_ABS)],     _iv1 = inv_vlm[(K_ABS) + 1];                     \
    const uchar256  _sh0 = sh_tbl[(K32)],        _sh1 = sh_tbl[(K32) + 1];                        \
    const bfloat128 _c00 = SHUF_BF16((D0), _sh0), _c01 = SHUF_BF16((D1), _sh0);                   \
    const bfloat128 _c02 = SHUF_BF16((D2), _sh0), _c03 = SHUF_BF16((D3), _sh0);                   \
    const bfloat128 _c10 = SHUF_BF16((D0), _sh1), _c11 = SHUF_BF16((D1), _sh1);                   \
    const bfloat128 _c12 = SHUF_BF16((D2), _sh1), _c13 = SHUF_BF16((D3), _sh1);                   \
    acc0 = v_bf16_mac_b(_c00, _iv0, acc0); acc1 = v_bf16_mac_b(_c01, _iv0, acc1);                 \
    acc2 = v_bf16_mac_b(_c02, _iv0, acc2); acc3 = v_bf16_mac_b(_c03, _iv0, acc3);                 \
    acc0 = v_bf16_mac_b(_c10, _iv1, acc0); acc1 = v_bf16_mac_b(_c11, _iv1, acc1);                 \
    acc2 = v_bf16_mac_b(_c12, _iv1, acc2); acc3 = v_bf16_mac_b(_c13, _iv1, acc3);                 \
} while (0)

// Solve 64x64 pair (A in lanes 0..63, B in lanes 64..127) directly into inv_vlm[0..63] + emit qk_intra!
static inline void solve_pair64(tensor kk_16, tensor qk_16, tensor qk_intra,
                                int mode, int m_or_item, int mk,
                                int64 lane_f32, ushort128 lane64_u16, uchar256 odd_b) {
    const float64 zero_f = 0.0f;
    const uchar256 z_u8 = (uchar256)0u;
    const int64 zi = 0;

    float64 h16_a = mid_vlm[0], lo16_a = mid_vlm[1], h32_a = mid_vlm[2], lo32_a = mid_vlm[3], nb_a = mid_vlm[4];
    float64 h16_b = mid_vlm[5], lo16_b = mid_vlm[6], h32_b = mid_vlm[7], lo32_b = mid_vlm[8], nb_b = mid_vlm[9];

    #pragma clang loop unroll(disable)
    for (int dg = 0; dg < 4; ++dg) {
        float64 h16a_c = BCAST_DG0(h16_a); h16_a = ROT_DG1(h16_a);
        float64 h32a_c = BCAST_DG0(h32_a); h32_a = ROT_DG1(h32_a);
        float64 nba_c  = BCAST_DG0(nb_a);  nb_a  = ROT_DG1(nb_a);
        float64 h16b_c = BCAST_DG0(h16_b); h16_b = ROT_DG1(h16_b);
        float64 h32b_c = BCAST_DG0(h32_b); h32_b = ROT_DG1(h32_b);
        float64 nbb_c  = BCAST_DG0(nb_b);  nb_b  = ROT_DG1(nb_b);

        #pragma clang loop unroll(disable)
        for (int hf = 0; hf < 2; ++hf) {
            #pragma clang loop unroll(disable)
            for (int q = 0; q < 2; ++q) {
                const int r_in_dg = (hf << 3) + (q << 2);
                const int r_base  = (dg << 4) + r_in_dg;

                // 1) Build 4 rows of (-L_A, -L_B) and (Q_A, Q_B) in FP32, pack to 2x64 bfloat128!
                float64 aa[4], ab[4], qa[4], qb[4];
                #pragma clang loop unroll(disable)
                for (int rr = 0; rr < 4; ++rr) {
                    const int r = r_base + rr;
                    const uchar256 sr = (uchar256)(0x80 | ((q << 2) + rr));
                    const float64 ka = v_f32_ld_tnsr_b((int5){0, r, mk, 0, 0}, kk_16);
                    const float64 qra = v_f32_ld_tnsr_b((int5){0, r, mk, 0, 0}, qk_16);
                    const float64 kb = (mode == 1) ? v_f32_ld_tnsr_b((int5){64, 64 + r, mk, 0, 0}, kk_16) : ka;
                    const float64 qrb = (mode == 1) ? v_f32_ld_tnsr_b((int5){64, 64 + r, mk, 0, 0}, qk_16) : qra;

                    const float64 ea = build_decay_row(dg, r_in_dg + rr, sr, h16a_c, h32a_c, lo16_a, lo32_a, diag_e0[r_in_dg + rr]);
                    const float64 eb = build_decay_row(dg, r_in_dg + rr, sr, h16b_c, h32b_c, lo16_b, lo32_b, diag_e1[r_in_dg + rr]);
                    const float64 ca = v_f32_shuffle_b(nba_c, sr, 0, zero_f);
                    const float64 cb = v_f32_shuffle_b(nbb_c, sr, 0, zero_f);

                    aa[rr] = ka * (ca * ea);
                    ab[rr] = kb * (cb * eb);
                    qa[rr] = v_f32_sel_leq_i32_b(lane_f32, r, qra * ea, zero_f);
                    qb[rr] = v_f32_sel_leq_i32_b(lane_f32, r, qrb * eb, zero_f);
                }

                bfloat128 ba0, ba1, ba2, ba3;
                DM_F32_QUAD_TO_BF16_LINEAR(aa[0], ab[0], aa[1], ab[1], aa[2], ab[2], aa[3], ab[3], ba0, ba1, ba2, ba3);
                bfloat128 bq0, bq1, bq2, bq3;
                DM_F32_QUAD_TO_BF16_LINEAR(qa[0], qb[0], qa[1], qb[1], qa[2], qb[2], qa[3], qb[3], bq0, bq1, bq2, bq3);

                // Emit Q_intra!
                if (mode == 0) {
                    const int m0 = m_or_item << 1, m1 = m0 + 1;
                    const int p0 = r_base >> 1;
                    const int64 q0i = as_int64(bq0), q1i = as_int64(bq1), q2i = as_int64(bq2), q3i = as_int64(bq3);
                    v_bf16_st_tnsr((int5){0, p0 + 0, m0, 0, 0}, qk_intra, as_bfloat128(v_i32_mov_dual_group_all_b(q1i, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), q0i)));
                    v_bf16_st_tnsr((int5){0, p0 + 0, m1, 0, 0}, qk_intra, as_bfloat128(v_i32_mov_dual_group_all_b(q0i, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), q1i)));
                    v_bf16_st_tnsr((int5){0, p0 + 1, m0, 0, 0}, qk_intra, as_bfloat128(v_i32_mov_dual_group_all_b(q3i, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), q2i)));
                    v_bf16_st_tnsr((int5){0, p0 + 1, m1, 0, 0}, qk_intra, as_bfloat128(v_i32_mov_dual_group_all_b(q2i, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), q3i)));
                } else {
                    const int m = m_or_item;
                    v_bf16_st_tnsr((int5){0, r_base + 0, m, 0, 0}, qk_intra, as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(bq0), DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi)));
                    v_bf16_st_tnsr((int5){0, r_base + 1, m, 0, 0}, qk_intra, as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(bq1), DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi)));
                    v_bf16_st_tnsr((int5){0, r_base + 2, m, 0, 0}, qk_intra, as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(bq2), DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi)));
                    v_bf16_st_tnsr((int5){0, r_base + 3, m, 0, 0}, qk_intra, as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(bq3), DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi)));
                    q_row_vlm[r_base + 0] = bq0; q_row_vlm[r_base + 1] = bq1;
                    q_row_vlm[r_base + 2] = bq2; q_row_vlm[r_base + 3] = bq3;
                }

                // 2) 4-Row Parallel 2x64 Forward Substitution in bfloat128 (ZERO RAW stalls!)
                bfloat128 acc0 = as_bfloat128(v_u16_sel_eq_u16_b(lane64_u16, (unsigned short)(r_base + 0), (ushort128)0x3f80u, (ushort128)0u));
                bfloat128 acc1 = as_bfloat128(v_u16_sel_eq_u16_b(lane64_u16, (unsigned short)(r_base + 1), (ushort128)0x3f80u, (ushort128)0u));
                bfloat128 acc2 = as_bfloat128(v_u16_sel_eq_u16_b(lane64_u16, (unsigned short)(r_base + 2), (ushort128)0x3f80u, (ushort128)0u));
                bfloat128 acc3 = as_bfloat128(v_u16_sel_eq_u16_b(lane64_u16, (unsigned short)(r_base + 3), (ushort128)0x3f80u, (ushort128)0u));

                // Columns 0..min(32, r_base)-1 (DG0 for A, DG2 for B) — 2x unrolled with VLM sh_tbl!
                if (r_base > 0) {
                    const bfloat128 d0 = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(ba0), DM_ALL_MASK, 0, 0, 2, 2, DM_ALL_DG, as_int64(ba0)));
                    const bfloat128 d1 = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(ba1), DM_ALL_MASK, 0, 0, 2, 2, DM_ALL_DG, as_int64(ba1)));
                    const bfloat128 d2 = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(ba2), DM_ALL_MASK, 0, 0, 2, 2, DM_ALL_DG, as_int64(ba2)));
                    const bfloat128 d3 = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(ba3), DM_ALL_MASK, 0, 0, 2, 2, DM_ALL_DG, as_int64(ba3)));
                    const int k_hi0 = (r_base < 32) ? r_base : 32;
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < k_hi0; k += 2) {
                        SOLVE64_BF16_COL4_PAIR(k, k, d0, d1, d2, d3);
                    }
                    // Columns 32..r_base-1 (DG1 for A, DG3 for B)
                    if (r_base > 32) {
                        const bfloat128 e0 = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(ba0), DM_ALL_MASK, 1, 1, 3, 3, DM_ALL_DG, as_int64(ba0)));
                        const bfloat128 e1 = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(ba1), DM_ALL_MASK, 1, 1, 3, 3, DM_ALL_DG, as_int64(ba1)));
                        const bfloat128 e2 = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(ba2), DM_ALL_MASK, 1, 1, 3, 3, DM_ALL_DG, as_int64(ba2)));
                        const bfloat128 e3 = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(ba3), DM_ALL_MASK, 1, 1, 3, 3, DM_ALL_DG, as_int64(ba3)));
                        #pragma clang loop unroll(disable)
                        for (int k = 32; k < r_base; k += 2) {
                            SOLVE64_BF16_COL4_PAIR(k, k - 32, e0, e1, e2, e3);
                        }
                    }
                }

                // 3) Finish 4x4 diagonal sub-block (broadcast active DG of ba1..ba3)
                const bfloat128 db1 = (r_base < 32)
                    ? as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(ba1), DM_ALL_MASK, 0, 0, 2, 2, DM_ALL_DG, as_int64(ba1)))
                    : as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(ba1), DM_ALL_MASK, 1, 1, 3, 3, DM_ALL_DG, as_int64(ba1)));
                const bfloat128 db2 = (r_base < 32)
                    ? as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(ba2), DM_ALL_MASK, 0, 0, 2, 2, DM_ALL_DG, as_int64(ba2)))
                    : as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(ba2), DM_ALL_MASK, 1, 1, 3, 3, DM_ALL_DG, as_int64(ba2)));
                const bfloat128 db3 = (r_base < 32)
                    ? as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(ba3), DM_ALL_MASK, 0, 0, 2, 2, DM_ALL_DG, as_int64(ba3)))
                    : as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(ba3), DM_ALL_MASK, 1, 1, 3, 3, DM_ALL_DG, as_int64(ba3)));
                const int k0 = r_base & 31;
                inv_vlm[r_base + 0] = acc0;
                {
                    const uchar256 sh0 = sh_tbl[k0 + 0];
                    acc1 = v_bf16_mac_b(SHUF_BF16(db1, sh0), acc0, acc1);
                    acc2 = v_bf16_mac_b(SHUF_BF16(db2, sh0), acc0, acc2);
                    acc3 = v_bf16_mac_b(SHUF_BF16(db3, sh0), acc0, acc3);
                }
                inv_vlm[r_base + 1] = acc1;
                {
                    const uchar256 sh1 = sh_tbl[k0 + 1];
                    acc2 = v_bf16_mac_b(SHUF_BF16(db2, sh1), acc1, acc2);
                    acc3 = v_bf16_mac_b(SHUF_BF16(db3, sh1), acc1, acc3);
                }
                inv_vlm[r_base + 2] = acc2;
                {
                    const uchar256 sh2 = sh_tbl[k0 + 2];
                    acc3 = v_bf16_mac_b(SHUF_BF16(db3, sh2), acc2, acc3);
                }
                inv_vlm[r_base + 3] = acc3;
            }
            h16a_c = v_f32_mov_group_b(h16a_c, DM_ALL_MASK, DM_SWAP_GRP, h16a_c);
            h32a_c = v_f32_mov_group_b(h32a_c, DM_ALL_MASK, DM_SWAP_GRP, h32a_c);
            nba_c  = v_f32_mov_group_b(nba_c,  DM_ALL_MASK, DM_SWAP_GRP, nba_c);
            h16b_c = v_f32_mov_group_b(h16b_c, DM_ALL_MASK, DM_SWAP_GRP, h16b_c);
            h32b_c = v_f32_mov_group_b(h32b_c, DM_ALL_MASK, DM_SWAP_GRP, h32b_c);
            nbb_c  = v_f32_mov_group_b(nbb_c,  DM_ALL_MASK, DM_SWAP_GRP, nbb_c);
        }
    }
}

void main(tensor t0, tensor t1, tensor t2, tensor t3,
          tensor t4, tensor t5, tensor t6,
          int mode) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int64 lane_f32 = (int64)read_lane_id_4b_b();
    const ushort128 lane128_u16 = read_lane_id_2b_b();
    const ushort128 lane64_u16  = lane128_u16 & (unsigned short)63u;
    const uchar256 odd_b = read_lane_id_1b_b() & (unsigned char)1u;
    const float log2e = 1.4426950408889634f;
    const int64 zi = 0;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 32; ++k) {
        sh_tbl[k] = (uchar256)(0x80u | (k << 1)) | odd_b;
    }

    #pragma clang loop unroll(disable)
    for (int item = start[1]; item < end[1]; ++item) {
        const int mk = (mode == 0) ? item : (item >> 1);
        float64 gc_pair[2], nb_pair[2];
        if (mode == 0) {
            const int m0 = item << 1, m1 = m0 + 1;
            gc_pair[0] = v_f32_ld_tnsr_b((int5){0,  m0, 0, 0, 0}, t2);
            nb_pair[0] = -v_f32_ld_tnsr_b((int5){64, m0, 0, 0, 0}, t2);
            gc_pair[1] = v_f32_ld_tnsr_b((int5){0,  m1, 0, 0, 0}, t2);
            nb_pair[1] = -v_f32_ld_tnsr_b((int5){64, m1, 0, 0, 0}, t2);
        } else {
            gc_pair[0] = v_f32_ld_tnsr_b((int5){0,  0, item, 0, 0}, t2);
            nb_pair[0] = -v_f32_ld_tnsr_b((int5){64, 0, item, 0, 0}, t2);
            gc_pair[1] = v_f32_ld_tnsr_b((int5){0,  1, item, 0, 0}, t2);
            nb_pair[1] = -v_f32_ld_tnsr_b((int5){64, 1, item, 0, 0}, t2);
        }
        #pragma clang loop unroll(disable)
        for (int s = 0; s < 2; ++s) {
            precompute_decay64(gc_pair[s], nb_pair[s], s, log2e);
        }
        solve_pair64(t0, t1, t3, mode, item, mk, lane_f32, lane64_u16, odd_b);

        if (mode == 0) {
            const int m0 = item << 1, m1 = m0 + 1;
            #pragma clang loop unroll(disable)
            for (int p = 0; p < 32; p += 2) {
                const int64 r0 = as_int64(inv_vlm[(p << 1) + 0]);
                const int64 r1 = as_int64(inv_vlm[(p << 1) + 1]);
                const int64 r2 = as_int64(inv_vlm[(p << 1) + 2]);
                const int64 r3 = as_int64(inv_vlm[(p << 1) + 3]);
                v_bf16_st_tnsr((int5){0, p + 0, m0, 0, 0}, t4, as_bfloat128(v_i32_mov_dual_group_all_b(r1, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), r0)));
                v_bf16_st_tnsr((int5){0, p + 0, m1, 0, 0}, t4, as_bfloat128(v_i32_mov_dual_group_all_b(r0, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), r1)));
                v_bf16_st_tnsr((int5){0, p + 1, m0, 0, 0}, t4, as_bfloat128(v_i32_mov_dual_group_all_b(r3, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), r2)));
                v_bf16_st_tnsr((int5){0, p + 1, m1, 0, 0}, t4, as_bfloat128(v_i32_mov_dual_group_all_b(r2, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), r3)));
            }
            continue;
        }

        const int m = item;
        const float64 gc_lo = gc_pair[0], gc_hi = gc_pair[1], nb_hi = nb_pair[1];

        // 1) Store M_L00 (t4), M_L11 (t5), and top 64 rows of M_mid (t6)
        #pragma clang loop unroll(disable)
        for (int r = 0; r < 64; r += 4) {
            const int64 v0 = as_int64(inv_vlm[r + 0]), v1 = as_int64(inv_vlm[r + 1]);
            const int64 v2 = as_int64(inv_vlm[r + 2]), v3 = as_int64(inv_vlm[r + 3]);
            // Top 64 of M_L00: [L00_inv | 0]
            v_bf16_st_tnsr((int5){0, r + 0, m, 0, 0}, t4, as_bfloat128(v_i32_mov_dual_group_all_b(v0, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi)));
            v_bf16_st_tnsr((int5){0, r + 1, m, 0, 0}, t4, as_bfloat128(v_i32_mov_dual_group_all_b(v1, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi)));
            v_bf16_st_tnsr((int5){0, r + 2, m, 0, 0}, t4, as_bfloat128(v_i32_mov_dual_group_all_b(v2, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi)));
            v_bf16_st_tnsr((int5){0, r + 3, m, 0, 0}, t4, as_bfloat128(v_i32_mov_dual_group_all_b(v3, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi)));
            // Bottom 64 of M_L11: [0 | L11_inv]
            v_bf16_st_tnsr((int5){0, 64 + r + 0, m, 0, 0}, t5, as_bfloat128(v_i32_mov_dual_group_all_b(v0, DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), zi)));
            v_bf16_st_tnsr((int5){0, 64 + r + 1, m, 0, 0}, t5, as_bfloat128(v_i32_mov_dual_group_all_b(v1, DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), zi)));
            v_bf16_st_tnsr((int5){0, 64 + r + 2, m, 0, 0}, t5, as_bfloat128(v_i32_mov_dual_group_all_b(v2, DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), zi)));
            v_bf16_st_tnsr((int5){0, 64 + r + 3, m, 0, 0}, t5, as_bfloat128(v_i32_mov_dual_group_all_b(v3, DM_ALL_MASK, 0, 0, 2, 3, MkWrA(0,0,3,3), zi)));
            // Identity blocks: M_L00[64..127] = [0|I], M_L11[0..63] = [I|0], M_mid[0..63] = [I|0]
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

        // 2) Bottom-left 64x64 off-diagonal: M_mid[64..127] = [-A10 | I_64] & qk_intra_128[64..127] = [Q10 | Q11]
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
                    const int64 id0 = as_int64(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 0), (ushort128)0x3f80u, (ushort128)0u));
                    const int64 id1 = as_int64(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 1), (ushort128)0x3f80u, (ushort128)0u));
                    const int64 id2 = as_int64(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 2), (ushort128)0x3f80u, (ushort128)0u));
                    const int64 id3 = as_int64(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 3), (ushort128)0x3f80u, (ushort128)0u));
                    v_bf16_st_tnsr((int5){0, 64 + r + 0, m, 0, 0}, t6, as_bfloat128(v_i32_mov_dual_group_all_b(m01, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), id0)));
                    v_bf16_st_tnsr((int5){0, 64 + r + 1, m, 0, 0}, t6, as_bfloat128(v_i32_mov_dual_group_all_b(m01, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), id1)));
                    v_bf16_st_tnsr((int5){0, 64 + r + 2, m, 0, 0}, t6, as_bfloat128(v_i32_mov_dual_group_all_b(m23, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), id2)));
                    v_bf16_st_tnsr((int5){0, 64 + r + 3, m, 0, 0}, t6, as_bfloat128(v_i32_mov_dual_group_all_b(m23, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), id3)));
                    v_bf16_st_tnsr((int5){0, 64 + r + 0, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(q01, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), as_int64(q_row_vlm[r + 0]))));
                    v_bf16_st_tnsr((int5){0, 64 + r + 1, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(q01, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), as_int64(q_row_vlm[r + 1]))));
                    v_bf16_st_tnsr((int5){0, 64 + r + 2, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(q23, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), as_int64(q_row_vlm[r + 2]))));
                    v_bf16_st_tnsr((int5){0, 64 + r + 3, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(q23, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), as_int64(q_row_vlm[r + 3]))));
                }
                eh_cur = v_f32_mov_group_b(eh_cur, DM_ALL_MASK, DM_SWAP_GRP, eh_cur);
                nb_cur = v_f32_mov_group_b(nb_cur, DM_ALL_MASK, DM_SWAP_GRP, nb_cur);
            }
        }
    }
}
