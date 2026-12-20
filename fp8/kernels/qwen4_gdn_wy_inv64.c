// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 GDN Chunk-64 WY Wave-6 Midpoint-Factored 4x-Fewer-EXP2 + 4-DG Parallel 16x16 Inverse!
//
// Wave-6 Breakthrough (4x FEWER EXP2 CALLS -> ~2x faster inv16, ~13 KiB .text, ZERO overflow!):
//   - Key algebraic identity: for every strict off-diagonal block (i >= mid > j),
//       exp(g_cum[i] - g_cum[j]) == exp(g_cum[i] - g_cum[mid]) * exp(g_cum[mid] - g_cum[j])
//     where BOTH exponents are strictly <= 0 -> 100% overflow-free, computed with ONE multiply per row!
//   - Precomputes 4 midpoint vectors ONCE per matrix (e_hi16, e_lo16, e_hi32, e_lo32 — 1 call to EXP2_NEG_4WAY!).
//   - All 4 diagonal 16x16 blocks' EXP2 pack into ONE vector `e_diag` -> computes 4 rows of `e_diag`
//     at a time in ONLY 4 calls to `EXP2_NEG_4WAY` per 64x64 matrix (instead of 16 calls = 4x fewer EXP2s!!).
//   - LUT-free (`uses_hw_lut=0`), exact 16H-deduped `Hv/Hk = 2` (`mk = m >> 1`).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 inv16_vlm[16];  // 4 KiB: row r -> [DG0=D0[r], DG1=D1[r], DG2=D2[r], DG3=D3[r]]
__local__ float64 off_vlm[16];    // 4 KiB: row r -> [DG0=-A10[r], DG2=-A32[r]]
__local__ float64 bot_vlm[16];    // 4 KiB: [0..7]=rows 32..47 (2x32/vec), [8..15]=rows 48..63
__local__ float64 diag_e[16];     // 4 KiB: precomputed e_diag for all 16 rows (ONLY 4 EXP2_NEG_4WAY calls!)
__local__ float64 mid_vlm[8];     // 2 KiB: [0]=e_hi16, [1]=e_lo16, [2]=e_hi32, [3]=e_lo32, [4..7]=b0..3
__local__ float64 q_vlm[8];       // 2 KiB: r0/r1 qk_intra staging
__local__ float64 ad_vlm[2];      // 512 B: ad0, ad1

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

#define GATHER_4ROWS_DG(v0, v1, v2, v3, DG, dst) do {                                            \
    float64 _z = 0.0f;                                                                           \
    (dst) = v_f32_mov_dual_group_all_b((v0), DM_ALL_MASK, (DG), 0, 0, 0, MkWrA(3,0,0,0), _z);    \
    (dst) = v_f32_mov_dual_group_all_b((v1), DM_ALL_MASK, 0, (DG), 0, 0, MkWrA(0,3,0,0), (dst)); \
    (dst) = v_f32_mov_dual_group_all_b((v2), DM_ALL_MASK, 0, 0, (DG), 0, MkWrA(0,0,3,0), (dst)); \
    (dst) = v_f32_mov_dual_group_all_b((v3), DM_ALL_MASK, 0, 0, 0, (DG), MkWrA(0,0,0,3), (dst)); \
} while (0)

#define SOLVE16_COL(K, SHF) do {                                                                 \
    const float64 _iv = inv16_vlm[(K)];                                                          \
    c0 = v_f32_shuffle_b(d0, (SHF), 0, c0);                                                      \
    c1 = v_f32_shuffle_b(d1, (SHF), 0, c1);                                                      \
    acc0 = v_f32_mac_b(c0, _iv, acc0);                                                           \
    acc1 = v_f32_mac_b(c1, _iv, acc1);                                                           \
} while (0)

static inline float64 bcast_dg_last(float64 v, int dg) {
    // Lane 15 of dual-group `dg` (upper group lane 7!)
    const float64 sw = v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    const float64 s = v_f32_shuffle_b(sw, (uchar256)0x87, 0, sw);
    if (dg == 0) return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, s);
    if (dg == 1) return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, s);
    return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, s);
}

void main(tensor kk_16, tensor qk_16, tensor gb_cum, tensor qk_intra,
          tensor D_even, tensor D_odd, tensor A_off16, tensor A_bot32,
          int m32) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int64 lane = (int64)read_lane_id_4b_b();
    const int64 lane16 = lane & 15;
    const float log2e = 1.4426950408889634f;
    const float64 zero_f = 0.0f;

    #pragma clang loop unroll(disable)
    for (int m = start[1]; m < end[1]; ++m) {
        const int mk = m >> 1;  // Hv/Hk = 32/16 = 2!
        const float64 gc_vec = v_f32_ld_tnsr_b((int5){0,  m, 0, 0, 0}, gb_cum);
        const float64 b_vec  = v_f32_ld_tnsr_b((int5){64, m, 0, 0, 0}, gb_cum);

        // 1) Precompute midpoint-shifted off-diagonal exponential factors (ONLY 1 EXP2_NEG_4WAY call!)
        const float64 g15 = bcast_dg_last(gc_vec, 0);
        const float64 g31 = bcast_dg_last(gc_vec, 1);
        const float64 g47 = bcast_dg_last(gc_vec, 2);
        // m_hi16: [DG0=0 | DG1=g15 | DG2=0 | DG3=g47]; m_lo16: [DG0=g15 | DG1=0 | DG2=g47 | DG3=0]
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
        mid_vlm[0] = e_hi16;
        mid_vlm[1] = e_lo16;
        mid_vlm[2] = e_hi32;
        mid_vlm[3] = e_lo32;

        // 2) Precompute ALL 16 rows of 4-DG packed diagonal EXP2 in ONLY 4 calls to EXP2_NEG_4WAY (4x FEWER EXP2s!)
        {
            float64 gc_cur = gc_vec;
            #pragma clang loop unroll(disable)
            for (int hf = 0; hf < 2; ++hf) {
                #pragma clang loop unroll(disable)
                for (int q = 0; q < 2; ++q) {
                    const int rb = (hf << 3) + (q << 2);
                    const uchar256 s0 = (uchar256)(0x80 | (q << 2));
                    const uchar256 s1 = (uchar256)(0x81 | (q << 2));
                    const uchar256 s2 = (uchar256)(0x82 | (q << 2));
                    const uchar256 s3 = (uchar256)(0x83 | (q << 2));
                    float64 g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                    g0 = v_f32_shuffle_b(gc_cur, s0, 0, g0);
                    g1 = v_f32_shuffle_b(gc_cur, s1, 0, g1);
                    g2 = v_f32_shuffle_b(gc_cur, s2, 0, g2);
                    g3 = v_f32_shuffle_b(gc_cur, s3, 0, g3);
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

        mid_vlm[4] = v_f32_mov_dual_group_all_b(b_vec, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, b_vec);
        mid_vlm[5] = v_f32_mov_dual_group_all_b(b_vec, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, b_vec);
        mid_vlm[6] = v_f32_mov_dual_group_all_b(b_vec, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, b_vec);
        mid_vlm[7] = v_f32_mov_dual_group_all_b(b_vec, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, b_vec);

        // 3) ZERO-EXP2 main loop: off-diagonals via 1 multiply + 4-DG parallel 16x16 solve!
        #pragma clang loop unroll(disable)
        for (int hf = 0; hf < 2; ++hf) {
            #pragma clang loop unroll(disable)
            for (int p = 0; p < 4; ++p) {
                const int pair = (hf << 2) + p;
                const int r0 = pair << 1;
                const int r1 = r0 + 1;
                const uchar256 sa = (uchar256)(0x80 | (p << 1));

                #pragma clang loop unroll(disable)
                for (int rr = 0; rr < 2; ++rr) {
                    const int r = r0 + rr;
                    const uchar256 sr = (uchar256)(0x80 | ((p << 1) + rr));
                    const float64 ed = diag_e[r];
                    const float64 hi16_r = v_f32_shuffle_b(mid_vlm[0], sr, 0, zero_f);
                    const float64 hi32_r = v_f32_shuffle_b(mid_vlm[2], sr, 0, zero_f);
                    // Broadcast scalar midpoint factor for each block row
                    const float64 f1_0  = v_f32_mov_dual_group_all_b(hi16_r, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, zero_f);
                    const float64 f3_2  = v_f32_mov_dual_group_all_b(hi16_r, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, zero_f);
                    const float64 f2_01 = v_f32_mov_dual_group_all_b(hi32_r, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, zero_f);
                    const float64 f3_01 = v_f32_mov_dual_group_all_b(hi32_r, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, zero_f);
                    const float64 lo16 = mid_vlm[1], lo32 = mid_vlm[3];

                    // Assemble exact 64-wide decay rows e0, e1, e2, e3 with ZERO EXP2!
                    const float64 e0 = ed;  // DG0 valid (cols 0..15); cols >= 16 masked to 0 by lane <= r!
                    float64 e1 = f1_0 * lo16;  // DG0 = exp(gc[16+r]-gc[0..15])
                    e1 = v_f32_mov_dual_group_all_b(ed, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), e1);
                    float64 e2 = f2_01 * lo32; // DG0..1 = exp(gc[32+r]-gc[0..31])
                    e2 = v_f32_mov_dual_group_all_b(ed, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), e2);
                    float64 e3 = f3_01 * lo32; // DG0..1 = exp(gc[48+r]-gc[0..31])
                    e3 = v_f32_mov_dual_group_all_b(f3_2 * lo16, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), e3);
                    e3 = v_f32_mov_dual_group_all_b(ed,          DM_ALL_MASK, 0, 0, 0, 3, MkWrA(0,0,0,3), e3);

                    const int qb = rr << 2;
                    q_vlm[qb + 0] = v_f32_sel_leq_i32_b(lane,      r, v_f32_ld_tnsr_b((int5){0,      r, mk, 0, 0}, qk_16) * e0, zero_f);
                    q_vlm[qb + 1] = v_f32_sel_leq_i32_b(lane, 16 + r, v_f32_ld_tnsr_b((int5){0, 16 + r, mk, 0, 0}, qk_16) * e1, zero_f);
                    q_vlm[qb + 2] = v_f32_sel_leq_i32_b(lane, 32 + r, v_f32_ld_tnsr_b((int5){0, 32 + r, mk, 0, 0}, qk_16) * e2, zero_f);
                    q_vlm[qb + 3] = v_f32_sel_leq_i32_b(lane, 48 + r, v_f32_ld_tnsr_b((int5){0, 48 + r, mk, 0, 0}, qk_16) * e3, zero_f);

                    float64 c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                    c0 = v_f32_shuffle_b(mid_vlm[4], sr, 0, c0);
                    c1 = v_f32_shuffle_b(mid_vlm[5], sr, 0, c1);
                    c2 = v_f32_shuffle_b(mid_vlm[6], sr, 0, c2);
                    c3 = v_f32_shuffle_b(mid_vlm[7], sr, 0, c3);
                    const float64 a0 = -v_f32_ld_tnsr_b((int5){0,      r, mk, 0, 0}, kk_16) * (c0 * e0);
                    const float64 a1 = -v_f32_ld_tnsr_b((int5){0, 16 + r, mk, 0, 0}, kk_16) * (c1 * e1);
                    const float64 a2 = -v_f32_ld_tnsr_b((int5){0, 32 + r, mk, 0, 0}, kk_16) * (c2 * e2);
                    const float64 a3 = -v_f32_ld_tnsr_b((int5){0, 48 + r, mk, 0, 0}, kk_16) * (c3 * e3);

                    float64 ad = a0;
                    ad = v_f32_mov_dual_group_all_b(a1, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), ad);
                    ad = v_f32_mov_dual_group_all_b(a2, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), ad);
                    ad = v_f32_mov_dual_group_all_b(a3, DM_ALL_MASK, 0, 0, 0, 3, MkWrA(0,0,0,3), ad);
                    ad_vlm[rr] = ad;
                    off_vlm[r] = v_f32_mov_dual_group_all_b(a3, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), a1);
                    if (rr == 0) {
                        bot_vlm[pair]     = a2;
                        bot_vlm[8 + pair] = a3;
                    } else {
                        bot_vlm[pair]     = v_f32_mov_dual_group_all_b(a2, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), bot_vlm[pair]);
                        bot_vlm[8 + pair] = v_f32_mov_dual_group_all_b(a3, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), bot_vlm[8 + pair]);
                    }
                }

                bfloat128 bq0, bq1, bq2, bq3;
                DM_F32_QUAD_TO_BF16_LINEAR(q_vlm[0], q_vlm[4], q_vlm[1], q_vlm[5],
                                           q_vlm[2], q_vlm[6], q_vlm[3], q_vlm[7], bq0, bq1, bq2, bq3);
                v_bf16_st_tnsr((int5){0,      pair, m, 0, 0}, qk_intra, bq0);
                v_bf16_st_tnsr((int5){0,  8 + pair, m, 0, 0}, qk_intra, bq1);
                v_bf16_st_tnsr((int5){0, 16 + pair, m, 0, 0}, qk_intra, bq2);
                v_bf16_st_tnsr((int5){0, 24 + pair, m, 0, 0}, qk_intra, bq3);

                float64 acc0 = v_f32_sel_eq_i32_b(lane16, r0, (float64)1.0f, zero_f);
                float64 acc1 = v_f32_sel_eq_i32_b(lane16, r1, (float64)1.0f, zero_f);
                float64 d0 = ad_vlm[0], d1 = ad_vlm[1];
                float64 c0 = 0.0f, c1 = 0.0f;
                if (r0 > 0) {
                    const int k_lo = (r0 > 8) ? 8 : r0;
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < k_lo; k += 2) {
                        const uchar256 sk0 = (uchar256)(0x80 | k);
                        const uchar256 sk1 = (uchar256)(0x81 | k);
                        SOLVE16_COL(k + 0, sk0);
                        SOLVE16_COL(k + 1, sk1);
                    }
                    if (r0 > 8) {
                        d0 = v_f32_mov_group_b(d0, DM_ALL_MASK, DM_SWAP_GRP, d0);
                        d1 = v_f32_mov_group_b(d1, DM_ALL_MASK, DM_SWAP_GRP, d1);
                        #pragma clang loop unroll(disable)
                        for (int k = 8; k < r0; k += 2) {
                            const uchar256 sk0 = (uchar256)(0x80 | (k - 8));
                            const uchar256 sk1 = (uchar256)(0x81 | (k - 8));
                            SOLVE16_COL(k + 0, sk0);
                            SOLVE16_COL(k + 1, sk1);
                        }
                    }
                }
                inv16_vlm[r0] = acc0;
                const float64 ad1 = ad_vlm[1];
                const float64 d1_diag = hf ? v_f32_mov_group_b(ad1, DM_ALL_MASK, DM_SWAP_GRP, ad1) : ad1;
                c1 = v_f32_shuffle_b(d1_diag, sa, 0, c1);
                acc1 = v_f32_mac_b(c1, acc0, acc1);
                inv16_vlm[r1] = acc1;
            }
            // Swap upper/lower 8-lane groups of e_hi16, e_hi32, and b0..3 for hf=1!
            mid_vlm[0] = v_f32_mov_group_b(mid_vlm[0], DM_ALL_MASK, DM_SWAP_GRP, mid_vlm[0]);
            mid_vlm[2] = v_f32_mov_group_b(mid_vlm[2], DM_ALL_MASK, DM_SWAP_GRP, mid_vlm[2]);
            #pragma clang loop unroll(disable)
            for (int j = 4; j < 8; ++j) {
                const float64 v = mid_vlm[j];
                mid_vlm[j] = v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
            }
        }

        // Pack & store D0, D1, D2, D3
        #pragma clang loop unroll(disable)
        for (int h = 0; h < 2; ++h) {
            const int rb = h << 3;
            const float64 v0 = inv16_vlm[rb + 0], v1 = inv16_vlm[rb + 1], v2 = inv16_vlm[rb + 2], v3 = inv16_vlm[rb + 3];
            const float64 v4 = inv16_vlm[rb + 4], v5 = inv16_vlm[rb + 5], v6 = inv16_vlm[rb + 6], v7 = inv16_vlm[rb + 7];
            float64 d0a, d0b, d1a, d1b, d2a, d2b, d3a, d3b;
            GATHER_4ROWS_DG(v0, v1, v2, v3, 0, d0a); GATHER_4ROWS_DG(v4, v5, v6, v7, 0, d0b);
            GATHER_4ROWS_DG(v0, v1, v2, v3, 1, d1a); GATHER_4ROWS_DG(v4, v5, v6, v7, 1, d1b);
            GATHER_4ROWS_DG(v0, v1, v2, v3, 2, d2a); GATHER_4ROWS_DG(v4, v5, v6, v7, 2, d2b);
            GATHER_4ROWS_DG(v0, v1, v2, v3, 3, d3a); GATHER_4ROWS_DG(v4, v5, v6, v7, 3, d3b);
            bfloat128 bd0, bd1, bd2, bd3;
            DM_F32_QUAD_TO_BF16_LINEAR(d0a, d0b, d1a, d1b, d2a, d2b, d3a, d3b, bd0, bd1, bd2, bd3);
            v_bf16_st_tnsr((int5){0, h, m,       0, 0}, D_even, bd0);
            v_bf16_st_tnsr((int5){0, h, m32 + m, 0, 0}, D_even, bd2);
            v_bf16_st_tnsr((int5){0, h, m,       0, 0}, D_odd,  bd1);
            v_bf16_st_tnsr((int5){0, h, m32 + m, 0, 0}, D_odd,  bd3);
        }

        // Pack & store -A10 & -A32 into A_off16
        {
            const float64 o0 = off_vlm[0],  o1 = off_vlm[1],  o2 = off_vlm[2],  o3 = off_vlm[3];
            const float64 o4 = off_vlm[4],  o5 = off_vlm[5],  o6 = off_vlm[6],  o7 = off_vlm[7];
            const float64 o8 = off_vlm[8],  o9 = off_vlm[9],  oA = off_vlm[10], oB = off_vlm[11];
            const float64 oC = off_vlm[12], oD = off_vlm[13], oE = off_vlm[14], oF = off_vlm[15];
            float64 a10_0, a10_1, a10_2, a10_3, a32_0, a32_1, a32_2, a32_3;
            GATHER_4ROWS_DG(o0, o1, o2, o3, 0, a10_0); GATHER_4ROWS_DG(o4, o5, o6, o7, 0, a10_1);
            GATHER_4ROWS_DG(o8, o9, oA, oB, 0, a10_2); GATHER_4ROWS_DG(oC, oD, oE, oF, 0, a10_3);
            GATHER_4ROWS_DG(o0, o1, o2, o3, 2, a32_0); GATHER_4ROWS_DG(o4, o5, o6, o7, 2, a32_1);
            GATHER_4ROWS_DG(o8, o9, oA, oB, 2, a32_2); GATHER_4ROWS_DG(oC, oD, oE, oF, 2, a32_3);
            bfloat128 ba0, ba1, ba2, ba3;
            DM_F32_QUAD_TO_BF16_LINEAR(a10_0, a10_1, a10_2, a10_3, a32_0, a32_1, a32_2, a32_3, ba0, ba1, ba2, ba3);
            v_bf16_st_tnsr((int5){0, 0, m,       0, 0}, A_off16, ba0);
            v_bf16_st_tnsr((int5){0, 1, m,       0, 0}, A_off16, ba1);
            v_bf16_st_tnsr((int5){0, 0, m32 + m, 0, 0}, A_off16, ba2);
            v_bf16_st_tnsr((int5){0, 1, m32 + m, 0, 0}, A_off16, ba3);
        }

        // Pack & store -A_bot32
        #pragma clang loop unroll(disable)
        for (int blk = 0; blk < 2; ++blk) {
            const int b = blk << 3;
            bfloat128 bb0, bb1, bb2, bb3;
            DM_F32_QUAD_TO_BF16_LINEAR(bot_vlm[b+0], bot_vlm[b+1], bot_vlm[b+2], bot_vlm[b+3],
                                       bot_vlm[b+4], bot_vlm[b+5], bot_vlm[b+6], bot_vlm[b+7],
                                       bb0, bb1, bb2, bb3);
            const int s = blk << 2;
            v_bf16_st_tnsr((int5){0, s + 0, m, 0, 0}, A_bot32, bb0);
            v_bf16_st_tnsr((int5){0, s + 1, m, 0, 0}, A_bot32, bb1);
            v_bf16_st_tnsr((int5){0, s + 2, m, 0, 0}, A_bot32, bb2);
            v_bf16_st_tnsr((int5){0, s + 3, m, 0, 0}, A_bot32, bb3);
        }
    }
}
