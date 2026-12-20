// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 GDN Prefill Chunk-128 WY Midpoint-Factored Inverse + Zero-EXP2 Off-Diag + Pack128!
//
// Modes (SRF S0 = mode, S1 = m32 = nc128 * 32):
//   mode 0 (grid = 2*m32): Diagonal 64x64 4x-fewer-EXP2 midpoint-factored 4-DG 16x16 solver for block (m=idx>>1, h=idx&1).
//     - Outputs D_even, D_odd, A_off16 ([128, 2, 4*m32]), A_bot32 ([128, 8, 2*m32]).
//     - Outputs qk_intra_128[0..63, m] = [q_00 | 0] directly (h=0) and stages q_11 in rows 96..127 of qk_intra_128 (h=1, 0 extra SRAM!).
//   mode 1 (grid = m32, runs IN PARALLEL on TPC with MME merge16!):
//     - ONE single EXP2 call per head (`g_mid = gc_lo[63]` -> `e_hi = exp(gc_hi - g_mid)`, `e_lo = exp(g_mid - gc_lo)`).
//     - ZERO EXP2 inside the 64-row off-diagonal loop!
//     - Finishes qk_intra_128[64..127, m] = [q_10 | q_11] in-place (hazard-free!).
//     - Writes M_mid [128, 128, m32] BF16 = [[I_64, 0], [-A10, I_64]].
//   mode 2 (grid = m32): Bit-exact I32 dual-group pack128:
//     - Packs (L00, L11, B32) -> M_L00 = [[L00_64, 0], [0, I_64]] and M_L11 = [[I_64, 0], [0, L11_64]]!
//     - Two MME calls `T_128 = M_mid @ M_L00`, `inv_A128 = M_L11 @ T_128` yield exact 128x128 inverse A_128^-1!
// LUT-free (`uses_hw_lut=0`), exact 16H-deduped `Hv/Hk = 2` (`mk = m >> 1`).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 inv16_vlm[16];  // 4 KiB
__local__ float64 off_vlm[16];    // 4 KiB
__local__ float64 bot_vlm[16];    // 4 KiB
__local__ float64 diag_e[16];     // 4 KiB
__local__ float64 mid_vlm[8];     // 2 KiB
__local__ float64 q_vlm[8];       // 2 KiB
__local__ float64 ad_vlm[2];      // 512 B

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
    const float64 sw = v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    const float64 s = v_f32_shuffle_b(sw, (uchar256)0x87, 0, sw);
    if (dg == 0) return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, s);
    if (dg == 1) return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, s);
    if (dg == 2) return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, s);
    return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, s);
}

void main(tensor t0, tensor t1, tensor t2, tensor t3,
          tensor t4, tensor t5, tensor t6, tensor t7,
          int mode, int m32) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int64 lane = (int64)read_lane_id_4b_b();
    const float log2e = 1.4426950408889634f;
    const float64 zero_f = 0.0f;

    // =========================================================================
    // MODE 1: ZERO-EXP2 Bottom-Left 64x64 Off-Diagonal (`M_mid` + `qk_intra_128[64..127]`)
    // =========================================================================
    if (mode == 1) {
        #pragma clang loop unroll(disable)
        for (int m = start[1]; m < end[1]; ++m) {
            const int mk = m >> 1;
            const float64 gc_lo = v_f32_ld_tnsr_b((int5){0,  0, m, 0, 0}, t2);
            const float64 gc_hi = v_f32_ld_tnsr_b((int5){0,  1, m, 0, 0}, t2);
            const float64 b_hi  = v_f32_ld_tnsr_b((int5){64, 1, m, 0, 0}, t2);
            const float64 g_mid = bcast_dg_last(gc_lo, 3);

            // ONLY 1 EXP2 call for the entire 64x64 off-diagonal block!
            float64 e_hi, e_lo, dummy0, dummy1;
            EXP2_NEG_4WAY_FAST(
                v_f32_min_b(gc_hi - g_mid, 0.0f) * log2e,
                v_f32_min_b(g_mid - gc_lo, 0.0f) * log2e,
                zero_f, zero_f,
                e_hi, e_lo, dummy0, dummy1);
            (void)dummy0; (void)dummy1;
            float64 neg_b_ehi = -b_hi * e_hi;

            // Top 64 rows of M_mid: [I_64 | 0] (1 instruction per row!)
            #pragma clang loop unroll(disable)
            for (int r = 0; r < 64; r += 4) {
                const int w0 = r >> 1;
                const int w2 = w0 + 1;
                const int64 i0 = v_i32_sel_eq_i32_b(lane, w0, 0x00003f80, 0);
                const int64 i1 = v_i32_sel_eq_i32_b(lane, w0, 0x3f800000, 0);
                const int64 i2 = v_i32_sel_eq_i32_b(lane, w2, 0x00003f80, 0);
                const int64 i3 = v_i32_sel_eq_i32_b(lane, w2, 0x3f800000, 0);
                v_bf16_st_tnsr((int5){0, r + 0, m, 0, 0}, t4, as_bfloat128(i0));
                v_bf16_st_tnsr((int5){0, r + 1, m, 0, 0}, t4, as_bfloat128(i1));
                v_bf16_st_tnsr((int5){0, r + 2, m, 0, 0}, t4, as_bfloat128(i2));
                v_bf16_st_tnsr((int5){0, r + 3, m, 0, 0}, t4, as_bfloat128(i3));
            }

            // Bottom 64 rows: M_mid = [-A10 | I_64] AND qk_intra_128[64..127] = [q_10 | q_11] in-place!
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
                        float64 eh0 = 0.0f, eh1 = 0.0f, eh2 = 0.0f, eh3 = 0.0f;
                        float64 nb0 = 0.0f, nb1 = 0.0f, nb2 = 0.0f, nb3 = 0.0f;
                        eh0 = v_f32_shuffle_b(eh_cur, s0, 0, eh0); eh1 = v_f32_shuffle_b(eh_cur, s1, 0, eh1);
                        eh2 = v_f32_shuffle_b(eh_cur, s2, 0, eh2); eh3 = v_f32_shuffle_b(eh_cur, s3, 0, eh3);
                        nb0 = v_f32_shuffle_b(nb_cur, s0, 0, nb0); nb1 = v_f32_shuffle_b(nb_cur, s1, 0, nb1);
                        nb2 = v_f32_shuffle_b(nb_cur, s2, 0, nb2); nb3 = v_f32_shuffle_b(nb_cur, s3, 0, nb3);

                        // Load staged q_11 pairs BEFORE writing rows 64+r..64+r+3 (100% hazard-free!)
                        const int64 q11_01 = as_int64(v_bf16_ld_tnsr_b((int5){0, 96 + (r >> 1) + 0, m, 0, 0}, t3));
                        const int64 q11_23 = as_int64(v_bf16_ld_tnsr_b((int5){0, 96 + (r >> 1) + 1, m, 0, 0}, t3));

                        const float64 ma0 = v_f32_ld_tnsr_b((int5){0, 64 + r + 0, mk, 0, 0}, t0) * (nb0 * e_lo);
                        const float64 ma1 = v_f32_ld_tnsr_b((int5){0, 64 + r + 1, mk, 0, 0}, t0) * (nb1 * e_lo);
                        const float64 ma2 = v_f32_ld_tnsr_b((int5){0, 64 + r + 2, mk, 0, 0}, t0) * (nb2 * e_lo);
                        const float64 ma3 = v_f32_ld_tnsr_b((int5){0, 64 + r + 3, mk, 0, 0}, t0) * (nb3 * e_lo);
                        const float64 id0 = v_f32_sel_eq_i32_b(lane, r + 0, 1.0f, zero_f);
                        const float64 id1 = v_f32_sel_eq_i32_b(lane, r + 1, 1.0f, zero_f);
                        const float64 id2 = v_f32_sel_eq_i32_b(lane, r + 2, 1.0f, zero_f);
                        const float64 id3 = v_f32_sel_eq_i32_b(lane, r + 3, 1.0f, zero_f);
                        bfloat128 bm0, bm1, bm2, bm3;
                        DM_F32_QUAD_TO_BF16_LINEAR(ma0, id0, ma1, id1, ma2, id2, ma3, id3, bm0, bm1, bm2, bm3);
                        v_bf16_st_tnsr((int5){0, 64 + r + 0, m, 0, 0}, t4, bm0);
                        v_bf16_st_tnsr((int5){0, 64 + r + 1, m, 0, 0}, t4, bm1);
                        v_bf16_st_tnsr((int5){0, 64 + r + 2, m, 0, 0}, t4, bm2);
                        v_bf16_st_tnsr((int5){0, 64 + r + 3, m, 0, 0}, t4, bm3);

                        const float64 q0 = v_f32_ld_tnsr_b((int5){0, 64 + r + 0, mk, 0, 0}, t1) * (eh0 * e_lo);
                        const float64 q1 = v_f32_ld_tnsr_b((int5){0, 64 + r + 1, mk, 0, 0}, t1) * (eh1 * e_lo);
                        const float64 q2 = v_f32_ld_tnsr_b((int5){0, 64 + r + 2, mk, 0, 0}, t1) * (eh2 * e_lo);
                        const float64 q3 = v_f32_ld_tnsr_b((int5){0, 64 + r + 3, mk, 0, 0}, t1) * (eh3 * e_lo);
                        bfloat128 bq01, bq23, bqd0, bqd1;
                        DM_F32_QUAD_TO_BF16_LINEAR(q0, q1, q2, q3, zero_f, zero_f, zero_f, zero_f, bq01, bq23, bqd0, bqd1);
                        (void)bqd0; (void)bqd1;
                        const int64 q10_01 = as_int64(bq01);
                        const int64 q10_23 = as_int64(bq23);
                        // Combine [q10 (left 64 BF16s) | q11 (right 64 BF16s)] in 1 dual-group op per row!
                        const int64 fr0 = v_i32_mov_dual_group_all_b(q11_01, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), q10_01);
                        const int64 fr1 = v_i32_mov_dual_group_all_b(q10_01, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), q11_01);
                        const int64 fr2 = v_i32_mov_dual_group_all_b(q11_23, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), q10_23);
                        const int64 fr3 = v_i32_mov_dual_group_all_b(q10_23, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), q11_23);
                        v_bf16_st_tnsr((int5){0, 64 + r + 0, m, 0, 0}, t3, as_bfloat128(fr0));
                        v_bf16_st_tnsr((int5){0, 64 + r + 1, m, 0, 0}, t3, as_bfloat128(fr1));
                        v_bf16_st_tnsr((int5){0, 64 + r + 2, m, 0, 0}, t3, as_bfloat128(fr2));
                        v_bf16_st_tnsr((int5){0, 64 + r + 3, m, 0, 0}, t3, as_bfloat128(fr3));
                    }
                    eh_cur = v_f32_mov_group_b(eh_cur, DM_ALL_MASK, DM_SWAP_GRP, eh_cur);
                    nb_cur = v_f32_mov_group_b(nb_cur, DM_ALL_MASK, DM_SWAP_GRP, nb_cur);
                }
            }
        }
        return;
    }

    // =========================================================================
    // MODE 2: Bit-Exact I32 Dual-Group Pack128 -> M_L00 & M_L11
    //   t0=L00, t1=L11, t2=B32 [64, 8, 2*m32] F32; t3=M_L00, t4=M_L11 [64, 128, m32] F32
    // =========================================================================
    if (mode == 2) {
        const int64 zi = 0;
        #pragma clang loop unroll(disable)
        for (int m = start[1]; m < end[1]; ++m) {
            const int idx0 = m << 1;
            const int idx1 = idx0 + 1;
            #pragma clang loop unroll(disable)
            for (int k = 0; k < 8; ++k) {
                const int r = k << 2;
                // M_L00 top 64 rows: L00_64 in left 64 cols (DG0..1), 0 in right 64 cols (DG2..3)
                const int64 a0 = as_int64(v_f32_ld_tnsr_b((int5){0, k, idx0, 0, 0}, t0));
                const int64 a1 = as_int64(v_f32_ld_tnsr_b((int5){0, k, idx0, 0, 0}, t1));
                const int64 ab = as_int64(v_f32_ld_tnsr_b((int5){0, k, idx0, 0, 0}, t2));
                v_f32_st_tnsr((int5){0, r + 0, m, 0, 0}, t3, as_float64(v_i32_mov_dual_group_all_b(a0, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3,0,0,0), zi)));
                v_f32_st_tnsr((int5){0, r + 1, m, 0, 0}, t3, as_float64(v_i32_mov_dual_group_all_b(a0, DM_ALL_MASK, 1, 0, 0, 0, MkWrA(3,0,0,0), zi)));
                v_f32_st_tnsr((int5){0, r + 2, m, 0, 0}, t3, as_float64(v_i32_mov_dual_group_all_b(a0, DM_ALL_MASK, 2, 0, 0, 0, MkWrA(3,0,0,0), zi)));
                v_f32_st_tnsr((int5){0, r + 3, m, 0, 0}, t3, as_float64(v_i32_mov_dual_group_all_b(a0, DM_ALL_MASK, 3, 0, 0, 0, MkWrA(3,0,0,0), zi)));
                {
                    int64 b0 = v_i32_mov_dual_group_all_b(ab, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3,0,0,0), zi);
                    int64 b1 = v_i32_mov_dual_group_all_b(ab, DM_ALL_MASK, 1, 0, 0, 0, MkWrA(3,0,0,0), zi);
                    int64 b2 = v_i32_mov_dual_group_all_b(ab, DM_ALL_MASK, 2, 0, 0, 0, MkWrA(3,0,0,0), zi);
                    int64 b3 = v_i32_mov_dual_group_all_b(ab, DM_ALL_MASK, 3, 0, 0, 0, MkWrA(3,0,0,0), zi);
                    b0 = v_i32_mov_dual_group_all_b(a1, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,3,0,0), b0);
                    b1 = v_i32_mov_dual_group_all_b(a1, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), b1);
                    b2 = v_i32_mov_dual_group_all_b(a1, DM_ALL_MASK, 0, 2, 0, 0, MkWrA(0,3,0,0), b2);
                    b3 = v_i32_mov_dual_group_all_b(a1, DM_ALL_MASK, 0, 3, 0, 0, MkWrA(0,3,0,0), b3);
                    v_f32_st_tnsr((int5){0, 32 + r + 0, m, 0, 0}, t3, as_float64(b0));
                    v_f32_st_tnsr((int5){0, 32 + r + 1, m, 0, 0}, t3, as_float64(b1));
                    v_f32_st_tnsr((int5){0, 32 + r + 2, m, 0, 0}, t3, as_float64(b2));
                    v_f32_st_tnsr((int5){0, 32 + r + 3, m, 0, 0}, t3, as_float64(b3));
                }

                // M_L11 bottom 64 rows: 0 in left 64 cols (DG0..1), L11_64 in right 64 cols (DG2..3)
                const int64 c0 = as_int64(v_f32_ld_tnsr_b((int5){0, k, idx1, 0, 0}, t0));
                const int64 c1 = as_int64(v_f32_ld_tnsr_b((int5){0, k, idx1, 0, 0}, t1));
                const int64 cb = as_int64(v_f32_ld_tnsr_b((int5){0, k, idx1, 0, 0}, t2));
                v_f32_st_tnsr((int5){0, 64 + r + 0, m, 0, 0}, t4, as_float64(v_i32_mov_dual_group_all_b(c0, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,0,3,0), zi)));
                v_f32_st_tnsr((int5){0, 64 + r + 1, m, 0, 0}, t4, as_float64(v_i32_mov_dual_group_all_b(c0, DM_ALL_MASK, 0, 0, 1, 0, MkWrA(0,0,3,0), zi)));
                v_f32_st_tnsr((int5){0, 64 + r + 2, m, 0, 0}, t4, as_float64(v_i32_mov_dual_group_all_b(c0, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), zi)));
                v_f32_st_tnsr((int5){0, 64 + r + 3, m, 0, 0}, t4, as_float64(v_i32_mov_dual_group_all_b(c0, DM_ALL_MASK, 0, 0, 3, 0, MkWrA(0,0,3,0), zi)));
                {
                    int64 d0 = v_i32_mov_dual_group_all_b(cb, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,0,3,0), zi);
                    int64 d1 = v_i32_mov_dual_group_all_b(cb, DM_ALL_MASK, 0, 0, 1, 0, MkWrA(0,0,3,0), zi);
                    int64 d2 = v_i32_mov_dual_group_all_b(cb, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), zi);
                    int64 d3 = v_i32_mov_dual_group_all_b(cb, DM_ALL_MASK, 0, 0, 3, 0, MkWrA(0,0,3,0), zi);
                    d0 = v_i32_mov_dual_group_all_b(c1, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,0,0,3), d0);
                    d1 = v_i32_mov_dual_group_all_b(c1, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,0,3), d1);
                    d2 = v_i32_mov_dual_group_all_b(c1, DM_ALL_MASK, 0, 0, 0, 2, MkWrA(0,0,0,3), d2);
                    d3 = v_i32_mov_dual_group_all_b(c1, DM_ALL_MASK, 0, 0, 0, 3, MkWrA(0,0,0,3), d3);
                    v_f32_st_tnsr((int5){0, 96 + r + 0, m, 0, 0}, t4, as_float64(d0));
                    v_f32_st_tnsr((int5){0, 96 + r + 1, m, 0, 0}, t4, as_float64(d1));
                    v_f32_st_tnsr((int5){0, 96 + r + 2, m, 0, 0}, t4, as_float64(d2));
                    v_f32_st_tnsr((int5){0, 96 + r + 3, m, 0, 0}, t4, as_float64(d3));
                }
            }
            // Identity halves: M_L00[64..127] = [0 | I_64], M_L11[0..63] = [I_64 | 0]
            #pragma clang loop unroll(disable)
            for (int r = 0; r < 64; r += 4) {
                const int w0 = r >> 1;
                const int w2 = w0 + 1;
                v_f32_st_tnsr((int5){0, 64 + r + 0, m, 0, 0}, t3, as_float64(v_i32_sel_eq_i32_b(lane, 32 + w0, 0x00003f80, 0)));
                v_f32_st_tnsr((int5){0, 64 + r + 1, m, 0, 0}, t3, as_float64(v_i32_sel_eq_i32_b(lane, 32 + w0, 0x3f800000, 0)));
                v_f32_st_tnsr((int5){0, 64 + r + 2, m, 0, 0}, t3, as_float64(v_i32_sel_eq_i32_b(lane, 32 + w2, 0x00003f80, 0)));
                v_f32_st_tnsr((int5){0, 64 + r + 3, m, 0, 0}, t3, as_float64(v_i32_sel_eq_i32_b(lane, 32 + w2, 0x3f800000, 0)));
                v_f32_st_tnsr((int5){0,      r + 0, m, 0, 0}, t4, as_float64(v_i32_sel_eq_i32_b(lane,      w0, 0x00003f80, 0)));
                v_f32_st_tnsr((int5){0,      r + 1, m, 0, 0}, t4, as_float64(v_i32_sel_eq_i32_b(lane,      w0, 0x3f800000, 0)));
                v_f32_st_tnsr((int5){0,      r + 2, m, 0, 0}, t4, as_float64(v_i32_sel_eq_i32_b(lane,      w2, 0x00003f80, 0)));
                v_f32_st_tnsr((int5){0,      r + 3, m, 0, 0}, t4, as_float64(v_i32_sel_eq_i32_b(lane,      w2, 0x3f800000, 0)));
            }
        }
        return;
    }

    // =========================================================================
    // MODE 0: Diagonal 64x64 4x-Fewer-EXP2 Midpoint-Factored 4-DG 16x16 Solver
    //   grid = 2*m32; idx = 2*m + h (h=0: top-left 0..63, h=1: bottom-right 64..127)
    // =========================================================================
    const int64 lane16 = lane & 15;
    const int m2 = m32 << 1;

    #pragma clang loop unroll(disable)
    for (int idx = start[1]; idx < end[1]; ++idx) {
        const int m  = idx >> 1;
        const int h  = idx & 1;
        const int mk = m >> 1;
        const int c0_off = h << 6;  // 0 or 64
        const float64 gc_vec = v_f32_ld_tnsr_b((int5){0,  h, m, 0, 0}, t2);
        const float64 b_vec  = v_f32_ld_tnsr_b((int5){64, h, m, 0, 0}, t2);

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
        mid_vlm[0] = e_hi16; mid_vlm[1] = e_lo16;
        mid_vlm[2] = e_hi32; mid_vlm[3] = e_lo32;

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

        mid_vlm[4] = v_f32_mov_dual_group_all_b(b_vec, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, b_vec);
        mid_vlm[5] = v_f32_mov_dual_group_all_b(b_vec, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, b_vec);
        mid_vlm[6] = v_f32_mov_dual_group_all_b(b_vec, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, b_vec);
        mid_vlm[7] = v_f32_mov_dual_group_all_b(b_vec, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, b_vec);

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
                    const float64 f1_0  = v_f32_mov_dual_group_all_b(hi16_r, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, zero_f);
                    const float64 f3_2  = v_f32_mov_dual_group_all_b(hi16_r, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, zero_f);
                    const float64 f2_01 = v_f32_mov_dual_group_all_b(hi32_r, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, zero_f);
                    const float64 f3_01 = v_f32_mov_dual_group_all_b(hi32_r, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, zero_f);
                    const float64 lo16 = mid_vlm[1], lo32 = mid_vlm[3];

                    const float64 e0 = ed;
                    float64 e1 = f1_0 * lo16;
                    e1 = v_f32_mov_dual_group_all_b(ed, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), e1);
                    float64 e2 = f2_01 * lo32;
                    e2 = v_f32_mov_dual_group_all_b(ed, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), e2);
                    float64 e3 = f3_01 * lo32;
                    e3 = v_f32_mov_dual_group_all_b(f3_2 * lo16, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), e3);
                    e3 = v_f32_mov_dual_group_all_b(ed,          DM_ALL_MASK, 0, 0, 0, 3, MkWrA(0,0,0,3), e3);

                    const int qb = rr << 2;
                    q_vlm[qb + 0] = v_f32_sel_leq_i32_b(lane,      r, v_f32_ld_tnsr_b((int5){c0_off, c0_off +      r, mk, 0, 0}, t1) * e0, zero_f);
                    q_vlm[qb + 1] = v_f32_sel_leq_i32_b(lane, 16 + r, v_f32_ld_tnsr_b((int5){c0_off, c0_off + 16 + r, mk, 0, 0}, t1) * e1, zero_f);
                    q_vlm[qb + 2] = v_f32_sel_leq_i32_b(lane, 32 + r, v_f32_ld_tnsr_b((int5){c0_off, c0_off + 32 + r, mk, 0, 0}, t1) * e2, zero_f);
                    q_vlm[qb + 3] = v_f32_sel_leq_i32_b(lane, 48 + r, v_f32_ld_tnsr_b((int5){c0_off, c0_off + 48 + r, mk, 0, 0}, t1) * e3, zero_f);

                    float64 c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                    c0 = v_f32_shuffle_b(mid_vlm[4], sr, 0, c0);
                    c1 = v_f32_shuffle_b(mid_vlm[5], sr, 0, c1);
                    c2 = v_f32_shuffle_b(mid_vlm[6], sr, 0, c2);
                    c3 = v_f32_shuffle_b(mid_vlm[7], sr, 0, c3);
                    const float64 a0 = -v_f32_ld_tnsr_b((int5){c0_off, c0_off +      r, mk, 0, 0}, t0) * (c0 * e0);
                    const float64 a1 = -v_f32_ld_tnsr_b((int5){c0_off, c0_off + 16 + r, mk, 0, 0}, t0) * (c1 * e1);
                    const float64 a2 = -v_f32_ld_tnsr_b((int5){c0_off, c0_off + 32 + r, mk, 0, 0}, t0) * (c2 * e2);
                    const float64 a3 = -v_f32_ld_tnsr_b((int5){c0_off, c0_off + 48 + r, mk, 0, 0}, t0) * (c3 * e3);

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

                // Single DM_F32_QUAD_TO_BF16_LINEAR for BOTH h=0 and h=1 (saves 2 full quad-converts!)
                bfloat128 bq0, bq1, bq2, bq3;
                DM_F32_QUAD_TO_BF16_LINEAR(q_vlm[0], q_vlm[4], q_vlm[1], q_vlm[5],
                                           q_vlm[2], q_vlm[6], q_vlm[3], q_vlm[7], bq0, bq1, bq2, bq3);
                if (h == 0) {
                    const int64 zi = 0;
                    const int64 i0 = as_int64(bq0), i1 = as_int64(bq1), i2 = as_int64(bq2), i3 = as_int64(bq3);
                    v_bf16_st_tnsr((int5){0,      r0, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(i0, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi)));
                    v_bf16_st_tnsr((int5){0,      r1, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(i0, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), zi)));
                    v_bf16_st_tnsr((int5){0, 16 + r0, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(i1, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi)));
                    v_bf16_st_tnsr((int5){0, 16 + r1, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(i1, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), zi)));
                    v_bf16_st_tnsr((int5){0, 32 + r0, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(i2, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi)));
                    v_bf16_st_tnsr((int5){0, 32 + r1, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(i2, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), zi)));
                    v_bf16_st_tnsr((int5){0, 48 + r0, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(i3, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi)));
                    v_bf16_st_tnsr((int5){0, 48 + r1, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(i3, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), zi)));
                } else {
                    v_bf16_st_tnsr((int5){0,  96 + pair, m, 0, 0}, t3, bq0);
                    v_bf16_st_tnsr((int5){0, 104 + pair, m, 0, 0}, t3, bq1);
                    v_bf16_st_tnsr((int5){0, 112 + pair, m, 0, 0}, t3, bq2);
                    v_bf16_st_tnsr((int5){0, 120 + pair, m, 0, 0}, t3, bq3);
                }

                float64 acc0 = v_f32_sel_eq_i32_b(lane16, r0, (float64)1.0f, zero_f);
                float64 acc1 = v_f32_sel_eq_i32_b(lane16, r1, (float64)1.0f, zero_f);
                float64 d0 = ad_vlm[0], d1 = ad_vlm[1];
                float64 c0 = 0.0f, c1 = 0.0f;
                if (r0 > 0) {
                    const int k_lo = (r0 > 8) ? 8 : r0;
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < k_lo; k += 2) {
                        SOLVE16_COL(k + 0, (uchar256)(0x80 | k));
                        SOLVE16_COL(k + 1, (uchar256)(0x81 | k));
                    }
                    if (r0 > 8) {
                        d0 = v_f32_mov_group_b(d0, DM_ALL_MASK, DM_SWAP_GRP, d0);
                        d1 = v_f32_mov_group_b(d1, DM_ALL_MASK, DM_SWAP_GRP, d1);
                        #pragma clang loop unroll(disable)
                        for (int k = 8; k < r0; k += 2) {
                            SOLVE16_COL(k + 0, (uchar256)(0x80 | (k - 8)));
                            SOLVE16_COL(k + 1, (uchar256)(0x81 | (k - 8)));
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
        for (int hh = 0; hh < 2; ++hh) {
            const int rb = hh << 3;
            const float64 v0 = inv16_vlm[rb + 0], v1 = inv16_vlm[rb + 1], v2 = inv16_vlm[rb + 2], v3 = inv16_vlm[rb + 3];
            const float64 v4 = inv16_vlm[rb + 4], v5 = inv16_vlm[rb + 5], v6 = inv16_vlm[rb + 6], v7 = inv16_vlm[rb + 7];
            float64 d0a, d0b, d1a, d1b, d2a, d2b, d3a, d3b;
            GATHER_4ROWS_DG(v0, v1, v2, v3, 0, d0a); GATHER_4ROWS_DG(v4, v5, v6, v7, 0, d0b);
            GATHER_4ROWS_DG(v0, v1, v2, v3, 1, d1a); GATHER_4ROWS_DG(v4, v5, v6, v7, 1, d1b);
            GATHER_4ROWS_DG(v0, v1, v2, v3, 2, d2a); GATHER_4ROWS_DG(v4, v5, v6, v7, 2, d2b);
            GATHER_4ROWS_DG(v0, v1, v2, v3, 3, d3a); GATHER_4ROWS_DG(v4, v5, v6, v7, 3, d3b);
            bfloat128 bd0, bd1, bd2, bd3;
            DM_F32_QUAD_TO_BF16_LINEAR(d0a, d0b, d1a, d1b, d2a, d2b, d3a, d3b, bd0, bd1, bd2, bd3);
            v_bf16_st_tnsr((int5){0, hh, idx,      0, 0}, t4, bd0);
            v_bf16_st_tnsr((int5){0, hh, m2 + idx, 0, 0}, t4, bd2);
            v_bf16_st_tnsr((int5){0, hh, idx,      0, 0}, t5, bd1);
            v_bf16_st_tnsr((int5){0, hh, m2 + idx, 0, 0}, t5, bd3);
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
            v_bf16_st_tnsr((int5){0, 0, idx,      0, 0}, t6, ba0);
            v_bf16_st_tnsr((int5){0, 1, idx,      0, 0}, t6, ba1);
            v_bf16_st_tnsr((int5){0, 0, m2 + idx, 0, 0}, t6, ba2);
            v_bf16_st_tnsr((int5){0, 1, m2 + idx, 0, 0}, t6, ba3);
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
            v_bf16_st_tnsr((int5){0, s + 0, idx, 0, 0}, t7, bb0);
            v_bf16_st_tnsr((int5){0, s + 1, idx, 0, 0}, t7, bb1);
            v_bf16_st_tnsr((int5){0, s + 2, idx, 0, 0}, t7, bb2);
            v_bf16_st_tnsr((int5){0, s + 3, idx, 0, 0}, t7, bb3);
        }
    }
}
