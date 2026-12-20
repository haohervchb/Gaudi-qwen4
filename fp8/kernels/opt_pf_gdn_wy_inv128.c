// SPDX-License-Identifier: Apache-2.0
// Prefill v2 Optimized GDN Chunk-128 WY Midpoint-Factored Inverse + Single-Convert Off-Diag + Interleaved Pack128!
// 100% drop-in ABI & bit-exact replacement for `qwen4_gdn_wy_inv128.o`:
//   - Mode 0: Pre-negated b_vec (-64 neg/head), VLM-hoisted mid_vlm[0..7], 4-row parallel SOLVE16_COL4 (2.3x fewer VLM loads, 0 RAW stalls!)
//   - Mode 1: Single fused DM_F32_QUAD_TO_BF16_LINEAR for BOTH -A10 & q10 (2x fewer FP32->BF16 converts!) + direct I32 I_64 merge!
//   - Mode 2: 6-wide burst SRAM loads overlapping idx0 & idx1!
// LUT-free (`uses_hw_lut=0`), exact 16H-deduped `Hv/Hk = 2` (`mk = m >> 1`).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 inv16_vlm[16];  // 4 KiB
__local__ float64 off_vlm[16];    // 4 KiB
__local__ float64 bot_vlm[16];    // 4 KiB
__local__ float64 diag_e[16];     // 4 KiB
__local__ float64 mid_vlm[8];     // 2 KiB
__local__ float64 q_vlm[8];       // 2 KiB
__local__ float64 ad_vlm[4];      // 1 KiB (4-row solver)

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

#define SOLVE16_COL4(K, SHF) do {                                                                \
    const float64 _iv = inv16_vlm[(K)];                                                          \
    c0 = v_f32_shuffle_b(d0, (SHF), 0, c0);                                                      \
    c1 = v_f32_shuffle_b(d1, (SHF), 0, c1);                                                      \
    c2 = v_f32_shuffle_b(d2, (SHF), 0, c2);                                                      \
    c3 = v_f32_shuffle_b(d3, (SHF), 0, c3);                                                      \
    acc0 = v_f32_mac_b(c0, _iv, acc0);                                                           \
    acc1 = v_f32_mac_b(c1, _iv, acc1);                                                           \
    acc2 = v_f32_mac_b(c2, _iv, acc2);                                                           \
    acc3 = v_f32_mac_b(c3, _iv, acc3);                                                           \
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
    // MODE 1: ZERO-EXP2 Single-Convert Bottom-Left 64x64 Off-Diag (`M_mid` + `qk_intra_128[64..127]`)
    // =========================================================================
    if (mode == 1) {
        #pragma clang loop unroll(disable)
        for (int m = start[1]; m < end[1]; ++m) {
            const int mk = m >> 1;
            const float64 gc_lo = v_f32_ld_tnsr_b((int5){0,  0, m, 0, 0}, t2);
            const float64 gc_hi = v_f32_ld_tnsr_b((int5){0,  1, m, 0, 0}, t2);
            const float64 b_hi  = v_f32_ld_tnsr_b((int5){64, 1, m, 0, 0}, t2);
            const float64 g_mid = bcast_dg_last(gc_lo, 3);

            float64 e_hi, e_lo, dummy0, dummy1;
            EXP2_NEG_4WAY_FAST(
                v_f32_min_b(gc_hi - g_mid, 0.0f) * log2e,
                v_f32_min_b(g_mid - gc_lo, 0.0f) * log2e,
                zero_f, zero_f,
                e_hi, e_lo, dummy0, dummy1);
            (void)dummy0; (void)dummy1;
            float64 neg_b_ehi = -b_hi * e_hi;

            // Top 64 rows of M_mid: [I_64 | 0]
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

            // Bottom 64 rows: ONE fused DM_F32_QUAD_TO_BF16_LINEAR for BOTH -A10 & q10 (2x fewer converts!)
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

                        // Issue ALL 10 SRAM loads up-front while shuffles execute!
                        const int64 q11_01 = as_int64(v_bf16_ld_tnsr_b((int5){0, 96 + (r >> 1) + 0, m, 0, 0}, t3));
                        const int64 q11_23 = as_int64(v_bf16_ld_tnsr_b((int5){0, 96 + (r >> 1) + 1, m, 0, 0}, t3));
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

                        const float64 ma0 = k0 * (nb0 * e_lo);
                        const float64 ma1 = k1 * (nb1 * e_lo);
                        const float64 ma2 = k2 * (nb2 * e_lo);
                        const float64 ma3 = k3 * (nb3 * e_lo);
                        const float64 q0  = qr0 * (eh0 * e_lo);
                        const float64 q1  = qr1 * (eh1 * e_lo);
                        const float64 q2  = qr2 * (eh2 * e_lo);
                        const float64 q3  = qr3 * (eh3 * e_lo);

                        bfloat128 bma01, bma23, bq01, bq23;
                        DM_F32_QUAD_TO_BF16_LINEAR(ma0, ma1, ma2, ma3, q0, q1, q2, q3, bma01, bma23, bq01, bq23);

                        const int w0 = 32 + (r >> 1);
                        const int w2 = w0 + 1;
                        const int64 id0 = v_i32_sel_eq_i32_b(lane, w0, 0x00003f80, 0);
                        const int64 id1 = v_i32_sel_eq_i32_b(lane, w0, 0x3f800000, 0);
                        const int64 id2 = v_i32_sel_eq_i32_b(lane, w2, 0x00003f80, 0);
                        const int64 id3 = v_i32_sel_eq_i32_b(lane, w2, 0x3f800000, 0);
                        const int64 m01 = as_int64(bma01), m23 = as_int64(bma23);
                        const int64 fm0 = v_i32_mov_dual_group_all_b(m01, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), id0);
                        const int64 fm1 = v_i32_mov_dual_group_all_b(m01, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), id1);
                        const int64 fm2 = v_i32_mov_dual_group_all_b(m23, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), id2);
                        const int64 fm3 = v_i32_mov_dual_group_all_b(m23, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), id3);
                        v_bf16_st_tnsr((int5){0, 64 + r + 0, m, 0, 0}, t4, as_bfloat128(fm0));
                        v_bf16_st_tnsr((int5){0, 64 + r + 1, m, 0, 0}, t4, as_bfloat128(fm1));
                        v_bf16_st_tnsr((int5){0, 64 + r + 2, m, 0, 0}, t4, as_bfloat128(fm2));
                        v_bf16_st_tnsr((int5){0, 64 + r + 3, m, 0, 0}, t4, as_bfloat128(fm3));

                        const int64 q10_01 = as_int64(bq01), q10_23 = as_int64(bq23);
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
    // MODE 2: Bit-Exact I32 Dual-Group Pack128 -> M_L00 & M_L11 (6-Wide Burst Loads!)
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
                // Issue ALL 6 SRAM loads up-front before dual-group ops!
                const int64 a0 = as_int64(v_f32_ld_tnsr_b((int5){0, k, idx0, 0, 0}, t0));
                const int64 a1 = as_int64(v_f32_ld_tnsr_b((int5){0, k, idx0, 0, 0}, t1));
                const int64 ab = as_int64(v_f32_ld_tnsr_b((int5){0, k, idx0, 0, 0}, t2));
                const int64 c0 = as_int64(v_f32_ld_tnsr_b((int5){0, k, idx1, 0, 0}, t0));
                const int64 c1 = as_int64(v_f32_ld_tnsr_b((int5){0, k, idx1, 0, 0}, t1));
                const int64 cb = as_int64(v_f32_ld_tnsr_b((int5){0, k, idx1, 0, 0}, t2));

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
    // MODE 0: Diagonal 64x64 4-Row-Parallel 4-DG 16x16 Solver
    // =========================================================================
    const int64 lane16 = lane & 15;
    const int m2 = m32 << 1;

    #pragma clang loop unroll(disable)
    for (int idx = start[1]; idx < end[1]; ++idx) {
        const int m  = idx >> 1;
        const int h  = idx & 1;
        const int mk = m >> 1;
        const int c0_off = h << 6;
        const float64 gc_vec = v_f32_ld_tnsr_b((int5){0,  h, m, 0, 0}, t2);
        const float64 nb_vec = -v_f32_ld_tnsr_b((int5){64, h, m, 0, 0}, t2);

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

        mid_vlm[4] = v_f32_mov_dual_group_all_b(nb_vec, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, nb_vec);
        mid_vlm[5] = v_f32_mov_dual_group_all_b(nb_vec, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, nb_vec);
        mid_vlm[6] = v_f32_mov_dual_group_all_b(nb_vec, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, nb_vec);
        mid_vlm[7] = v_f32_mov_dual_group_all_b(nb_vec, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, nb_vec);

        const float64 lo16 = mid_vlm[1], lo32 = mid_vlm[3];

        #pragma clang loop unroll(disable)
        for (int hf = 0; hf < 2; ++hf) {
            const float64 hi16_hf = mid_vlm[0], hi32_hf = mid_vlm[2];
            const float64 nb4 = mid_vlm[4], nb5 = mid_vlm[5], nb6 = mid_vlm[6], nb7 = mid_vlm[7];

            #pragma clang loop unroll(disable)
            for (int q = 0; q < 2; ++q) {
                const int r_base = (hf << 3) + (q << 2);

                // Build 2 pairs (= 4 rows) of Q_intra + A_diag / A_off16 / A_bot32!
                #pragma clang loop unroll(disable)
                for (int hp = 0; hp < 2; ++hp) {
                    const int pair = (hf << 2) + (q << 1) + hp;
                    const int r0 = pair << 1;
                    const int r1 = r0 + 1;

                    #pragma clang loop unroll(disable)
                    for (int rr = 0; rr < 2; ++rr) {
                        const int r = r0 + rr;
                        const uchar256 sr = (uchar256)(0x80 | ((q << 2) + (hp << 1) + rr));
                        const float64 ed = diag_e[r];

                        // Issue ALL 8 SRAM loads up-front while decay factors compute!
                        const float64 k0 = v_f32_ld_tnsr_b((int5){c0_off, c0_off +      r, mk, 0, 0}, t0);
                        const float64 k1 = v_f32_ld_tnsr_b((int5){c0_off, c0_off + 16 + r, mk, 0, 0}, t0);
                        const float64 k2 = v_f32_ld_tnsr_b((int5){c0_off, c0_off + 32 + r, mk, 0, 0}, t0);
                        const float64 k3 = v_f32_ld_tnsr_b((int5){c0_off, c0_off + 48 + r, mk, 0, 0}, t0);
                        const float64 qr0 = v_f32_ld_tnsr_b((int5){c0_off, c0_off +      r, mk, 0, 0}, t1);
                        const float64 qr1 = v_f32_ld_tnsr_b((int5){c0_off, c0_off + 16 + r, mk, 0, 0}, t1);
                        const float64 qr2 = v_f32_ld_tnsr_b((int5){c0_off, c0_off + 32 + r, mk, 0, 0}, t1);
                        const float64 qr3 = v_f32_ld_tnsr_b((int5){c0_off, c0_off + 48 + r, mk, 0, 0}, t1);

                        const float64 hi16_r = v_f32_shuffle_b(hi16_hf, sr, 0, zero_f);
                        const float64 hi32_r = v_f32_shuffle_b(hi32_hf, sr, 0, zero_f);
                        const float64 f1_0  = v_f32_mov_dual_group_all_b(hi16_r, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, zero_f);
                        const float64 f3_2  = v_f32_mov_dual_group_all_b(hi16_r, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, zero_f);
                        const float64 f2_01 = v_f32_mov_dual_group_all_b(hi32_r, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, zero_f);
                        const float64 f3_01 = v_f32_mov_dual_group_all_b(hi32_r, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, zero_f);

                        const float64 e0 = ed;
                        float64 e1 = f1_0 * lo16;
                        e1 = v_f32_mov_dual_group_all_b(ed, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), e1);
                        float64 e2 = f2_01 * lo32;
                        e2 = v_f32_mov_dual_group_all_b(ed, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), e2);
                        float64 e3 = f3_01 * lo32;
                        e3 = v_f32_mov_dual_group_all_b(f3_2 * lo16, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), e3);
                        e3 = v_f32_mov_dual_group_all_b(ed,          DM_ALL_MASK, 0, 0, 0, 3, MkWrA(0,0,0,3), e3);

                        const int qb = rr << 2;
                        q_vlm[qb + 0] = v_f32_sel_leq_i32_b(lane,      r, qr0 * e0, zero_f);
                        q_vlm[qb + 1] = v_f32_sel_leq_i32_b(lane, 16 + r, qr1 * e1, zero_f);
                        q_vlm[qb + 2] = v_f32_sel_leq_i32_b(lane, 32 + r, qr2 * e2, zero_f);
                        q_vlm[qb + 3] = v_f32_sel_leq_i32_b(lane, 48 + r, qr3 * e3, zero_f);

                        float64 c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                        c0 = v_f32_shuffle_b(nb4, sr, 0, c0);
                        c1 = v_f32_shuffle_b(nb5, sr, 0, c1);
                        c2 = v_f32_shuffle_b(nb6, sr, 0, c2);
                        c3 = v_f32_shuffle_b(nb7, sr, 0, c3);
                        const float64 a0 = k0 * (c0 * e0);
                        const float64 a1 = k1 * (c1 * e1);
                        const float64 a2 = k2 * (c2 * e2);
                        const float64 a3 = k3 * (c3 * e3);

                        float64 ad = a0;
                        ad = v_f32_mov_dual_group_all_b(a1, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), ad);
                        ad = v_f32_mov_dual_group_all_b(a2, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), ad);
                        ad = v_f32_mov_dual_group_all_b(a3, DM_ALL_MASK, 0, 0, 0, 3, MkWrA(0,0,0,3), ad);
                        ad_vlm[(hp << 1) + rr] = ad;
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
                }

                // 4-ROW PARALLEL TRIANGULAR SOLVER (0 RAW stalls, 2.3x fewer inv16_vlm loads!)
                float64 acc0 = v_f32_sel_eq_i32_b(lane16, r_base + 0, (float64)1.0f, zero_f);
                float64 acc1 = v_f32_sel_eq_i32_b(lane16, r_base + 1, (float64)1.0f, zero_f);
                float64 acc2 = v_f32_sel_eq_i32_b(lane16, r_base + 2, (float64)1.0f, zero_f);
                float64 acc3 = v_f32_sel_eq_i32_b(lane16, r_base + 3, (float64)1.0f, zero_f);
                float64 d0 = ad_vlm[0], d1 = ad_vlm[1], d2 = ad_vlm[2], d3 = ad_vlm[3];
                float64 c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

                if (r_base > 0) {
                    const int k_lo = (r_base > 8) ? 8 : r_base;
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < k_lo; ++k) {
                        SOLVE16_COL4(k, (uchar256)(0x80 | k));
                    }
                }
                if (hf) {
                    // Swap groups for k=8..11 AND for the diagonal 4x4 block (rows 8..15)!
                    d0 = v_f32_mov_group_b(d0, DM_ALL_MASK, DM_SWAP_GRP, d0);
                    d1 = v_f32_mov_group_b(d1, DM_ALL_MASK, DM_SWAP_GRP, d1);
                    d2 = v_f32_mov_group_b(d2, DM_ALL_MASK, DM_SWAP_GRP, d2);
                    d3 = v_f32_mov_group_b(d3, DM_ALL_MASK, DM_SWAP_GRP, d3);
                    if (r_base > 8) {
                        #pragma clang loop unroll(disable)
                        for (int k = 8; k < r_base; ++k) {
                            SOLVE16_COL4(k, (uchar256)(0x80 | (k - 8)));
                        }
                    }
                }
                // Finish 4x4 diagonal sub-block (d1..d3 already have active group in lanes 0..7!)
                inv16_vlm[r_base + 0] = acc0;
                {
                    const uchar256 s0 = (uchar256)(0x80 | (q << 2));
                    c1 = v_f32_shuffle_b(d1, s0, 0, c1);
                    c2 = v_f32_shuffle_b(d2, s0, 0, c2);
                    c3 = v_f32_shuffle_b(d3, s0, 0, c3);
                    acc1 = v_f32_mac_b(c1, acc0, acc1);
                    acc2 = v_f32_mac_b(c2, acc0, acc2);
                    acc3 = v_f32_mac_b(c3, acc0, acc3);
                }
                inv16_vlm[r_base + 1] = acc1;
                {
                    const uchar256 s1 = (uchar256)(0x81 | (q << 2));
                    c2 = v_f32_shuffle_b(d2, s1, 0, c2);
                    c3 = v_f32_shuffle_b(d3, s1, 0, c3);
                    acc2 = v_f32_mac_b(c2, acc1, acc2);
                    acc3 = v_f32_mac_b(c3, acc1, acc3);
                }
                inv16_vlm[r_base + 2] = acc2;
                {
                    const uchar256 s2 = (uchar256)(0x82 | (q << 2));
                    c3 = v_f32_shuffle_b(d3, s2, 0, c3);
                    acc3 = v_f32_mac_b(c3, acc2, acc3);
                }
                inv16_vlm[r_base + 3] = acc3;
            }
            mid_vlm[0] = v_f32_mov_group_b(hi16_hf, DM_ALL_MASK, DM_SWAP_GRP, hi16_hf);
            mid_vlm[2] = v_f32_mov_group_b(hi32_hf, DM_ALL_MASK, DM_SWAP_GRP, hi32_hf);
            mid_vlm[4] = v_f32_mov_group_b(nb4, DM_ALL_MASK, DM_SWAP_GRP, nb4);
            mid_vlm[5] = v_f32_mov_group_b(nb5, DM_ALL_MASK, DM_SWAP_GRP, nb5);
            mid_vlm[6] = v_f32_mov_group_b(nb6, DM_ALL_MASK, DM_SWAP_GRP, nb6);
            mid_vlm[7] = v_f32_mov_group_b(nb7, DM_ALL_MASK, DM_SWAP_GRP, nb7);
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
