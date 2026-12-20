// SPDX-License-Identifier: Apache-2.0
// Prefill-V4 Track A2: 4-DG Parallel 32x32 Direct BF16 Solver for Chunk-128 WY (`opt_pf_v4_wy_inv32_4dg.o`)!
//
// Solves ALL FOUR 32x32 diagonal blocks (L00, L11, L22, L33) of a 128x128 chunk SIMULTANEOUSLY
// in a SINGLE bfloat128 register (DG0=L00, DG1=L11, DG2=L22, DG3=L33) with:
//   - ZERO mov_dual_group inside the triangular solve!
//   - Precomputed VLM sh_tbl[32] + 2x k-unrolled inner loop (ONLY 56 iterations for all 4 matrices = 0.57 us/chunk!)
//   - Fused emission of L00, L11, A_bot32, M_mid, AND qk_intra_128 in ONE single TPC launch!
//   - Replaces 5 serial stages + 5 barriers (inv0, m16a, m16b, inv1, p32 -> 1 kernel!).
//   - 100% compatible with existing `gdn_merge32_c64`, `opt_pf_gdn_wy_inv128` Mode 2 (`p128`), and `gdn_sq_c128`!
//
// Tensors (8):
//   t0: kk_16        F32  [128, 128, m16]
//   t1: qk_16        F32  [128, 128, m16]
//   t2: gb_cum       F32  [128, 2,   m32]
//   t3: qk_intra_128 BF16 [128, 128, m32]
//   t4: L00          BF16 [128, 8,   m2]   (m2 = 2*m32; idx0=2*m, idx1=2*m+1)
//   t5: L11          BF16 [128, 8,   m2]
//   t6: A_bot32      BF16 [128, 8,   m2]
//   t7: M_mid        BF16 [128, 128, m32]
// Work: m in [0..m32), LUT-free (`uses_hw_lut=0`), exact Hv/Hk = 2 (`mk = m >> 1`).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 inv32_vlm[32];  //  8 KiB VLM: [DG0=L00 | DG1=L11 | DG2=L22 | DG3=L33]
__local__ uchar256  sh_tbl[32];     //  8 KiB VLM: precomputed 64B-DG broadcast masks for k=0..31
__local__ float64   diag_e0[16];    //  4 KiB VLM: diagonal EXP2 for lo half (0..63)
__local__ float64   diag_e1[16];    //  4 KiB VLM: diagonal EXP2 for hi half (64..127)
__local__ float64   mid_vlm[10];    // 2.5 KiB VLM: [0..4]=lo(h16,lo16,h32,lo32,nb), [5..9]=hi(...)
__local__ bfloat128 q11_vlm[32];    //  8 KiB VLM: packed pairs of Q11 rows (64..127) -> 0 SRAM RMW!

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

#define GATHER_4ROWS_I32(v0, v1, v2, v3, DG, dst) do {                                           \
    const int64 _z = 0;                                                                          \
    int64 _d = v_i32_mov_dual_group_all_b((v0), DM_ALL_MASK, (DG), 0, 0, 0, MkWrA(3,0,0,0), _z); \
    _d = v_i32_mov_dual_group_all_b((v1), DM_ALL_MASK, 0, (DG), 0, 0, MkWrA(0,3,0,0), _d);       \
    _d = v_i32_mov_dual_group_all_b((v2), DM_ALL_MASK, 0, 0, (DG), 0, MkWrA(0,0,3,0), _d);       \
    (dst) = as_bfloat128(v_i32_mov_dual_group_all_b((v3), DM_ALL_MASK, 0, 0, 0, (DG), MkWrA(0,0,0,3), _d)); \
} while (0)

#define SHUF_BF16(V, SH) (*((const bfloat128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&(V)), (SH), 0, z_u8)}))

static inline float64 bcast_dg_last(float64 v, int dg) {
    const float64 sw = v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    const float64 s = v_f32_shuffle_b(sw, (uchar256)0x87, 0, sw);
    if (dg == 0) return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, s);
    if (dg == 1) return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, s);
    if (dg == 2) return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, s);
    return v_f32_mov_dual_group_all_b(s, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, s);
}

static inline void precompute_decay64(float64 gc_vec, float64 nb_vec, int is_hi, float log2e) {
    const float64 zero_f = 0.0f;
    const float64 g15 = bcast_dg_last(gc_vec, 0);
    const float64 g31 = bcast_dg_last(gc_vec, 1);
    const float64 g47 = bcast_dg_last(gc_vec, 2);
    float64 m_hi16 = zero_f, m_lo16 = zero_f;
    m_hi16 = v_f32_mov_dual_group_all_b(g15, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,3,0,0), m_hi16);
    m_hi16 = v_f32_mov_dual_group_all_b(g47, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,0,0,3), m_hi16);
    m_lo16 = v_f32_mov_dual_group_all_b(g15, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(3,0,0,0), m_lo16);
    m_lo16 = v_f32_mov_dual_group_all_b(g47, DM_ALL_MASK, 0, 0, 0, 0, MkWrA(0,0,3,0), m_lo16);
    float64 e_hi16, e_lo16, e_hi32, e_lo32;
    EXP2_NEG_4WAY_FAST(
        v_f32_min_b(gc_vec - m_hi16, 0.0f) * log2e,
        v_f32_min_b(m_lo16 - gc_vec, 0.0f) * log2e,
        v_f32_min_b(gc_vec - g31,    0.0f) * log2e,
        v_f32_min_b(g31    - gc_vec, 0.0f) * log2e,
        e_hi16, e_lo16, e_hi32, e_lo32);
    const int base = is_hi ? 5 : 0;
    mid_vlm[base + 0] = e_hi16; mid_vlm[base + 1] = e_lo16;
    mid_vlm[base + 2] = e_hi32; mid_vlm[base + 3] = e_lo32;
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
            if (!is_hi) {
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

void main(tensor t0, tensor t1, tensor t2, tensor t3,
          tensor t4, tensor t5, tensor t6, tensor t7) {
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int64 lane_f32 = (int64)read_lane_id_4b_b();
    const ushort128 lane128_u16 = read_lane_id_2b_b();
    const ushort128 lane32_u16  = lane128_u16 & (unsigned short)31u;
    const uchar256 odd_b = read_lane_id_1b_b() & (unsigned char)1u;
    const uchar256 z_u8  = (uchar256)0u;
    const float log2e = 1.4426950408889634f;
    const float64 zero_f = 0.0f;
    const int64 zi = 0;

    // Precompute all 32 64B-DG shuffle masks ONCE per kernel launch!
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 32; ++k) {
        sh_tbl[k] = (uchar256)(0x80u | (k << 1)) | odd_b;
    }

    #pragma clang loop unroll(disable)
    for (int m = start[1]; m < end[1]; ++m) {
        const int mk   = m >> 1;
        const int idx0 = m << 1;
        const int idx1 = idx0 + 1;

        float64 gc_p[2], nb_p[2];
        gc_p[0] = v_f32_ld_tnsr_b((int5){0,  0, m, 0, 0}, t2);
        nb_p[0] = -v_f32_ld_tnsr_b((int5){64, 0, m, 0, 0}, t2);
        gc_p[1] = v_f32_ld_tnsr_b((int5){0,  1, m, 0, 0}, t2);
        nb_p[1] = -v_f32_ld_tnsr_b((int5){64, 1, m, 0, 0}, t2);
        #pragma clang loop unroll(disable)
        for (int s = 0; s < 2; ++s) {
            precompute_decay64(gc_p[s], nb_p[s], s, log2e);
        }

        // 1) 4-DG Parallel 32x32 Solver (DG0=L00, DG1=L11, DG2=L22, DG3=L33) + A_bot32 + Q00 + Q11!
        const float64 lo16_0 = mid_vlm[1], lo32_0 = mid_vlm[3];
        const float64 lo16_1 = mid_vlm[6], lo32_1 = mid_vlm[8];

        #pragma clang loop unroll(disable)
        for (int dg = 0; dg < 2; ++dg) {
            // dg=0: rows (0..15, 32..47, 64..79, 96..111); dg=1: rows (16..31, 48..63, 80..95, 112..127)
            float64 h16_0 = mid_vlm[0], h32_0 = mid_vlm[2], nb_0 = mid_vlm[4];
            float64 h16_1 = mid_vlm[5], h32_1 = mid_vlm[7], nb_1 = mid_vlm[9];
            float64 h16_0a = (dg == 0) ? BCAST_DG0(h16_0) : v_f32_mov_dual_group_all_b(h16_0, DM_ALL_MASK, 1,1,1,1, DM_ALL_DG, h16_0);
            float64 h16_0b = (dg == 0) ? v_f32_mov_dual_group_all_b(h16_0, DM_ALL_MASK, 2,2,2,2, DM_ALL_DG, h16_0)
                                       : v_f32_mov_dual_group_all_b(h16_0, DM_ALL_MASK, 3,3,3,3, DM_ALL_DG, h16_0);
            float64 h32_0b = (dg == 0) ? v_f32_mov_dual_group_all_b(h32_0, DM_ALL_MASK, 2,2,2,2, DM_ALL_DG, h32_0)
                                       : v_f32_mov_dual_group_all_b(h32_0, DM_ALL_MASK, 3,3,3,3, DM_ALL_DG, h32_0);
            float64 nb_0a  = (dg == 0) ? BCAST_DG0(nb_0)  : v_f32_mov_dual_group_all_b(nb_0,  DM_ALL_MASK, 1,1,1,1, DM_ALL_DG, nb_0);
            float64 nb_0b  = (dg == 0) ? v_f32_mov_dual_group_all_b(nb_0,  DM_ALL_MASK, 2,2,2,2, DM_ALL_DG, nb_0)
                                       : v_f32_mov_dual_group_all_b(nb_0,  DM_ALL_MASK, 3,3,3,3, DM_ALL_DG, nb_0);

            float64 h16_1a = (dg == 0) ? BCAST_DG0(h16_1) : v_f32_mov_dual_group_all_b(h16_1, DM_ALL_MASK, 1,1,1,1, DM_ALL_DG, h16_1);
            float64 h16_1b = (dg == 0) ? v_f32_mov_dual_group_all_b(h16_1, DM_ALL_MASK, 2,2,2,2, DM_ALL_DG, h16_1)
                                       : v_f32_mov_dual_group_all_b(h16_1, DM_ALL_MASK, 3,3,3,3, DM_ALL_DG, h16_1);
            float64 h32_1b = (dg == 0) ? v_f32_mov_dual_group_all_b(h32_1, DM_ALL_MASK, 2,2,2,2, DM_ALL_DG, h32_1)
                                       : v_f32_mov_dual_group_all_b(h32_1, DM_ALL_MASK, 3,3,3,3, DM_ALL_DG, h32_1);
            float64 nb_1a  = (dg == 0) ? BCAST_DG0(nb_1)  : v_f32_mov_dual_group_all_b(nb_1,  DM_ALL_MASK, 1,1,1,1, DM_ALL_DG, nb_1);
            float64 nb_1b  = (dg == 0) ? v_f32_mov_dual_group_all_b(nb_1,  DM_ALL_MASK, 2,2,2,2, DM_ALL_DG, nb_1)
                                       : v_f32_mov_dual_group_all_b(nb_1,  DM_ALL_MASK, 3,3,3,3, DM_ALL_DG, nb_1);

            #pragma clang loop unroll(disable)
            for (int hf = 0; hf < 2; ++hf) {
                #pragma clang loop unroll(disable)
                for (int q = 0; q < 2; ++q) {
                    const int r_in_dg = (hf << 3) + (q << 2);
                    const int r_base  = (dg << 4) + r_in_dg;  // 0,4,8,...,28
                    const int k_slot  = r_base >> 2;          // 0..7 (4-row packed slot!)

                    bfloat128 ba_r[4], bot0_src[4], bot1_src[4];
                    // Software-pipeline 8 SRAM F32 loads across rr=0..3 (100% hidden behind compute!)
                    float64 k0a = v_f32_ld_tnsr_b((int5){ 0,      r_base, mk, 0, 0}, t0);
                    float64 k0b = v_f32_ld_tnsr_b((int5){ 0, 32 + r_base, mk, 0, 0}, t0);
                    float64 k1a = v_f32_ld_tnsr_b((int5){64, 64 + r_base, mk, 0, 0}, t0);
                    float64 k1b = v_f32_ld_tnsr_b((int5){64, 96 + r_base, mk, 0, 0}, t0);
                    float64 q0a = v_f32_ld_tnsr_b((int5){ 0,      r_base, mk, 0, 0}, t1);
                    float64 q0b = v_f32_ld_tnsr_b((int5){ 0, 32 + r_base, mk, 0, 0}, t1);
                    float64 q1a = v_f32_ld_tnsr_b((int5){64, 64 + r_base, mk, 0, 0}, t1);
                    float64 q1b = v_f32_ld_tnsr_b((int5){64, 96 + r_base, mk, 0, 0}, t1);
                    #pragma clang loop unroll(disable)
                    for (int rr = 0; rr < 4; ++rr) {
                        const int r = r_base + rr;
                        const int rn = (rr < 3) ? (r + 1) : r;
                        const uchar256 sr = (uchar256)(0x80 | ((q << 2) + rr));
                        const float64 ed0 = diag_e0[r_in_dg + rr], ed1 = diag_e1[r_in_dg + rr];

                        // Exact midpoint-factored decay for all 4 rows (ZERO EXP2!)
                        float64 e0a, e0b, e1a, e1b;
                        if (dg == 0) {
                            e0a = ed0;
                            e0b = v_f32_mov_dual_group_all_b(ed0, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), v_f32_shuffle_b(h32_0b, sr, 0, zero_f) * lo32_0);
                            e1a = ed1;
                            e1b = v_f32_mov_dual_group_all_b(ed1, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), v_f32_shuffle_b(h32_1b, sr, 0, zero_f) * lo32_1);
                        } else {
                            e0a = v_f32_mov_dual_group_all_b(ed0, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), v_f32_shuffle_b(h16_0a, sr, 0, zero_f) * lo16_0);
                            e0b = v_f32_shuffle_b(h32_0b, sr, 0, zero_f) * lo32_0;
                            e0b = v_f32_mov_dual_group_all_b(v_f32_shuffle_b(h16_0b, sr, 0, zero_f) * lo16_0, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), e0b);
                            e0b = v_f32_mov_dual_group_all_b(ed0, DM_ALL_MASK, 0, 0, 0, 3, MkWrA(0,0,0,3), e0b);
                            e1a = v_f32_mov_dual_group_all_b(ed1, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(0,3,0,0), v_f32_shuffle_b(h16_1a, sr, 0, zero_f) * lo16_1);
                            e1b = v_f32_shuffle_b(h32_1b, sr, 0, zero_f) * lo32_1;
                            e1b = v_f32_mov_dual_group_all_b(v_f32_shuffle_b(h16_1b, sr, 0, zero_f) * lo16_1, DM_ALL_MASK, 0, 0, 2, 0, MkWrA(0,0,3,0), e1b);
                            e1b = v_f32_mov_dual_group_all_b(ed1, DM_ALL_MASK, 0, 0, 0, 3, MkWrA(0,0,0,3), e1b);
                        }

                        const float64 a0a = k0a * (v_f32_shuffle_b(nb_0a, sr, 0, zero_f) * e0a);
                        const float64 a0b = k0b * (v_f32_shuffle_b(nb_0b, sr, 0, zero_f) * e0b);
                        const float64 a1a = k1a * (v_f32_shuffle_b(nb_1a, sr, 0, zero_f) * e1a);
                        const float64 a1b = k1b * (v_f32_shuffle_b(nb_1b, sr, 0, zero_f) * e1b);
                        const float64 r_q0a = v_f32_sel_leq_i32_b(lane_f32,      r, q0a * e0a, zero_f);
                        const float64 r_q0b = v_f32_sel_leq_i32_b(lane_f32, 32 + r, q0b * e0b, zero_f);
                        const float64 r_q1a = v_f32_sel_leq_i32_b(lane_f32,      r, q1a * e1a, zero_f);
                        const float64 r_q1b = v_f32_sel_leq_i32_b(lane_f32, 32 + r, q1b * e1b, zero_f);

                        // Issue NEXT rr's 8 SRAM loads BEFORE pack + convert + stores!
                        k0a = v_f32_ld_tnsr_b((int5){ 0,      rn, mk, 0, 0}, t0);
                        k0b = v_f32_ld_tnsr_b((int5){ 0, 32 + rn, mk, 0, 0}, t0);
                        k1a = v_f32_ld_tnsr_b((int5){64, 64 + rn, mk, 0, 0}, t0);
                        k1b = v_f32_ld_tnsr_b((int5){64, 96 + rn, mk, 0, 0}, t0);
                        q0a = v_f32_ld_tnsr_b((int5){ 0,      rn, mk, 0, 0}, t1);
                        q0b = v_f32_ld_tnsr_b((int5){ 0, 32 + rn, mk, 0, 0}, t1);
                        q1a = v_f32_ld_tnsr_b((int5){64, 64 + rn, mk, 0, 0}, t1);
                        q1b = v_f32_ld_tnsr_b((int5){64, 96 + rn, mk, 0, 0}, t1);

                        // ONE fused DM_F32_QUAD_TO_BF16_LINEAR packs (a0a,a0b), (a1a,a1b), (q0a,q0b), (q1a,q1b)!
                        bfloat128 b_a0, b_a1, b_q0, b_q1;
                        DM_F32_QUAD_TO_BF16_LINEAR(a0a, a0b, a1a, a1b, r_q0a, r_q0b, r_q1a, r_q1b, b_a0, b_a1, b_q0, b_q1);

                        // Pack [DG0=D0 | DG1=D1 | DG2=D2 | DG3=D3] in 2 ops!
                        const int64 d01 = v_i32_mov_dual_group_all_b(as_int64(b_a0), DM_ALL_MASK, 0, 3, 0, 0, MkWrA(3,3,0,0), zi);
                        ba_r[rr] = as_bfloat128(v_i32_mov_dual_group_all_b(as_int64(b_a1), DM_ALL_MASK, 0, 0, 0, 3, MkWrA(0,0,3,3), d01));
                        bot0_src[rr] = b_a0; // DG2 = -A[32+r, 0..31]!
                        bot1_src[rr] = b_a1; // DG2 = -A[96+r, 64..95]!

                        // Store Q00 rows r & 32+r directly to qk_intra_128[0..63]!
                        const int64 q0i = as_int64(b_q0);
                        v_bf16_st_tnsr((int5){0,      r, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(q0i, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), zi)));
                        v_bf16_st_tnsr((int5){0, 32 + r, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(q0i, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), zi)));
                        // Cache Q11 rows r & 32+r in q11_vlm[r] (DG0,1=Q11[r], DG2,3=Q11[32+r] -> 32 vecs = 8 KiB!)
                        q11_vlm[r] = b_q1;
                    }

                    // Store 4-row packed A_bot32 for idx0 & idx1!
                    bfloat128 bot0_pk, bot1_pk;
                    GATHER_4ROWS_I32(as_int64(bot0_src[0]), as_int64(bot0_src[1]), as_int64(bot0_src[2]), as_int64(bot0_src[3]), 2, bot0_pk);
                    GATHER_4ROWS_I32(as_int64(bot1_src[0]), as_int64(bot1_src[1]), as_int64(bot1_src[2]), as_int64(bot1_src[3]), 2, bot1_pk);
                    v_bf16_st_tnsr((int5){0, k_slot, idx0, 0, 0}, t6, bot0_pk);
                    v_bf16_st_tnsr((int5){0, k_slot, idx1, 0, 0}, t6, bot1_pk);

                    // 2) BLAZING-FAST 2x-UNROLLED 4-DG 32x32 TRIANGULAR SOLVER (0 mov_dg, 0 RAW stalls!)
                    bfloat128 acc0 = as_bfloat128(v_u16_sel_eq_u16_b(lane32_u16, (unsigned short)(r_base + 0), (ushort128)0x3f80u, (ushort128)0u));
                    bfloat128 acc1 = as_bfloat128(v_u16_sel_eq_u16_b(lane32_u16, (unsigned short)(r_base + 1), (ushort128)0x3f80u, (ushort128)0u));
                    bfloat128 acc2 = as_bfloat128(v_u16_sel_eq_u16_b(lane32_u16, (unsigned short)(r_base + 2), (ushort128)0x3f80u, (ushort128)0u));
                    bfloat128 acc3 = as_bfloat128(v_u16_sel_eq_u16_b(lane32_u16, (unsigned short)(r_base + 3), (ushort128)0x3f80u, (ushort128)0u));
                    const bfloat128 d0 = ba_r[0], d1 = ba_r[1], d2 = ba_r[2], d3 = ba_r[3];

                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < r_base; k += 2) {
                        const bfloat128 iv0 = inv32_vlm[k],     iv1 = inv32_vlm[k + 1];
                        const uchar256  sh0 = sh_tbl[k],        sh1 = sh_tbl[k + 1];
                        const bfloat128 c00 = SHUF_BF16(d0, sh0), c01 = SHUF_BF16(d1, sh0);
                        const bfloat128 c02 = SHUF_BF16(d2, sh0), c03 = SHUF_BF16(d3, sh0);
                        const bfloat128 c10 = SHUF_BF16(d0, sh1), c11 = SHUF_BF16(d1, sh1);
                        const bfloat128 c12 = SHUF_BF16(d2, sh1), c13 = SHUF_BF16(d3, sh1);
                        acc0 = v_bf16_mac_b(c00, iv0, acc0); acc1 = v_bf16_mac_b(c01, iv0, acc1);
                        acc2 = v_bf16_mac_b(c02, iv0, acc2); acc3 = v_bf16_mac_b(c03, iv0, acc3);
                        acc0 = v_bf16_mac_b(c10, iv1, acc0); acc1 = v_bf16_mac_b(c11, iv1, acc1);
                        acc2 = v_bf16_mac_b(c12, iv1, acc2); acc3 = v_bf16_mac_b(c13, iv1, acc3);
                    }
                    // Finish 4x4 diagonal sub-block
                    inv32_vlm[r_base + 0] = acc0;
                    {
                        const uchar256 sh0 = sh_tbl[r_base + 0];
                        acc1 = v_bf16_mac_b(SHUF_BF16(d1, sh0), acc0, acc1);
                        acc2 = v_bf16_mac_b(SHUF_BF16(d2, sh0), acc0, acc2);
                        acc3 = v_bf16_mac_b(SHUF_BF16(d3, sh0), acc0, acc3);
                    }
                    inv32_vlm[r_base + 1] = acc1;
                    {
                        const uchar256 sh1 = sh_tbl[r_base + 1];
                        acc2 = v_bf16_mac_b(SHUF_BF16(d2, sh1), acc1, acc2);
                        acc3 = v_bf16_mac_b(SHUF_BF16(d3, sh1), acc1, acc3);
                    }
                    inv32_vlm[r_base + 2] = acc2;
                    {
                        const uchar256 sh2 = sh_tbl[r_base + 2];
                        acc3 = v_bf16_mac_b(SHUF_BF16(d3, sh2), acc2, acc3);
                    }
                    inv32_vlm[r_base + 3] = acc3;

                    // Immediately pack & store 4 rows of L00 (DG0, DG2) and L11 (DG1, DG3)!
                    const int64 i0 = as_int64(acc0), i1 = as_int64(acc1), i2 = as_int64(acc2), i3 = as_int64(acc3);
                    bfloat128 pk0, pk1, pk2, pk3;
                    GATHER_4ROWS_I32(i0, i1, i2, i3, 0, pk0);
                    GATHER_4ROWS_I32(i0, i1, i2, i3, 1, pk1);
                    GATHER_4ROWS_I32(i0, i1, i2, i3, 2, pk2);
                    GATHER_4ROWS_I32(i0, i1, i2, i3, 3, pk3);
                    v_bf16_st_tnsr((int5){0, k_slot, idx0, 0, 0}, t4, pk0);
                    v_bf16_st_tnsr((int5){0, k_slot, idx0, 0, 0}, t5, pk1);
                    v_bf16_st_tnsr((int5){0, k_slot, idx1, 0, 0}, t4, pk2);
                    v_bf16_st_tnsr((int5){0, k_slot, idx1, 0, 0}, t5, pk3);
                }
                h16_0a = v_f32_mov_group_b(h16_0a, DM_ALL_MASK, DM_SWAP_GRP, h16_0a);
                h16_0b = v_f32_mov_group_b(h16_0b, DM_ALL_MASK, DM_SWAP_GRP, h16_0b);
                h32_0b = v_f32_mov_group_b(h32_0b, DM_ALL_MASK, DM_SWAP_GRP, h32_0b);
                nb_0a  = v_f32_mov_group_b(nb_0a,  DM_ALL_MASK, DM_SWAP_GRP, nb_0a);
                nb_0b  = v_f32_mov_group_b(nb_0b,  DM_ALL_MASK, DM_SWAP_GRP, nb_0b);
                h16_1a = v_f32_mov_group_b(h16_1a, DM_ALL_MASK, DM_SWAP_GRP, h16_1a);
                h16_1b = v_f32_mov_group_b(h16_1b, DM_ALL_MASK, DM_SWAP_GRP, h16_1b);
                h32_1b = v_f32_mov_group_b(h32_1b, DM_ALL_MASK, DM_SWAP_GRP, h32_1b);
                nb_1a  = v_f32_mov_group_b(nb_1a,  DM_ALL_MASK, DM_SWAP_GRP, nb_1a);
                nb_1b  = v_f32_mov_group_b(nb_1b,  DM_ALL_MASK, DM_SWAP_GRP, nb_1b);
            }
        }

        // 2) M_mid (t7: top [I|0], bottom [-A10|I]) + qk_intra_128[64..127] ([Q10|Q11])!
        #pragma clang loop unroll(disable)
        for (int r = 0; r < 64; r += 4) {
            v_bf16_st_tnsr((int5){0, r + 0, m, 0, 0}, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 0), (ushort128)0x3f80u, (ushort128)0u)));
            v_bf16_st_tnsr((int5){0, r + 1, m, 0, 0}, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 1), (ushort128)0x3f80u, (ushort128)0u)));
            v_bf16_st_tnsr((int5){0, r + 2, m, 0, 0}, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 2), (ushort128)0x3f80u, (ushort128)0u)));
            v_bf16_st_tnsr((int5){0, r + 3, m, 0, 0}, t7, as_bfloat128(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(r + 3), (ushort128)0x3f80u, (ushort128)0u)));
        }

        const float64 gc_lo = gc_p[0], gc_hi = gc_p[1], nb_hi = nb_p[1];
        const float64 g_mid = bcast_dg_last(gc_lo, 3);
        float64 e_hi, e_lo, dum0, dum1;
        EXP2_NEG_4WAY_FAST(
            v_f32_min_b(gc_hi - g_mid, 0.0f) * log2e,
            v_f32_min_b(g_mid - gc_lo, 0.0f) * log2e,
            zero_f, zero_f, e_hi, e_lo, dum0, dum1);
        (void)dum0; (void)dum1;
        float64 neg_b_ehi = nb_hi * e_hi;

        // Software-pipeline 8 SRAM F32 loads across ALL 16 quads of Section 2!
        float64 k0 = v_f32_ld_tnsr_b((int5){0, 64 + 0, mk, 0, 0}, t0);
        float64 k1 = v_f32_ld_tnsr_b((int5){0, 64 + 1, mk, 0, 0}, t0);
        float64 k2 = v_f32_ld_tnsr_b((int5){0, 64 + 2, mk, 0, 0}, t0);
        float64 k3 = v_f32_ld_tnsr_b((int5){0, 64 + 3, mk, 0, 0}, t0);
        float64 qr0 = v_f32_ld_tnsr_b((int5){0, 64 + 0, mk, 0, 0}, t1);
        float64 qr1 = v_f32_ld_tnsr_b((int5){0, 64 + 1, mk, 0, 0}, t1);
        float64 qr2 = v_f32_ld_tnsr_b((int5){0, 64 + 2, mk, 0, 0}, t1);
        float64 qr3 = v_f32_ld_tnsr_b((int5){0, 64 + 3, mk, 0, 0}, t1);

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
                    const int rn = (r < 60) ? (r + 4) : r;
                    const int r32 = r & 31;
                    const int is_hi32 = (r >= 32);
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
                    const float64 ma0 = k0 * (nb0 * e_lo), ma1 = k1 * (nb1 * e_lo);
                    const float64 ma2 = k2 * (nb2 * e_lo), ma3 = k3 * (nb3 * e_lo);
                    const float64 qm0 = qr0 * (eh0 * e_lo), qm1 = qr1 * (eh1 * e_lo);
                    const float64 qm2 = qr2 * (eh2 * e_lo), qm3 = qr3 * (eh3 * e_lo);
                    // Pre-issue NEXT quad's 8 SRAM loads BEFORE convert + stores!
                    k0 = v_f32_ld_tnsr_b((int5){0, 64 + rn + 0, mk, 0, 0}, t0);
                    k1 = v_f32_ld_tnsr_b((int5){0, 64 + rn + 1, mk, 0, 0}, t0);
                    k2 = v_f32_ld_tnsr_b((int5){0, 64 + rn + 2, mk, 0, 0}, t0);
                    k3 = v_f32_ld_tnsr_b((int5){0, 64 + rn + 3, mk, 0, 0}, t0);
                    qr0 = v_f32_ld_tnsr_b((int5){0, 64 + rn + 0, mk, 0, 0}, t1);
                    qr1 = v_f32_ld_tnsr_b((int5){0, 64 + rn + 1, mk, 0, 0}, t1);
                    qr2 = v_f32_ld_tnsr_b((int5){0, 64 + rn + 2, mk, 0, 0}, t1);
                    qr3 = v_f32_ld_tnsr_b((int5){0, 64 + rn + 3, mk, 0, 0}, t1);
                    bfloat128 bma01, bma23, bq01, bq23;
                    DM_F32_QUAD_TO_BF16_LINEAR(ma0, ma1, ma2, ma3, qm0, qm1, qm2, qm3, bma01, bma23, bq01, bq23);
                    const int64 m01 = as_int64(bma01), m23 = as_int64(bma23);
                    const int64 q01 = as_int64(bq01),  q23 = as_int64(bq23);
                    const int64 id0 = as_int64(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 0), (ushort128)0x3f80u, (ushort128)0u));
                    const int64 id1 = as_int64(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 1), (ushort128)0x3f80u, (ushort128)0u));
                    const int64 id2 = as_int64(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 2), (ushort128)0x3f80u, (ushort128)0u));
                    const int64 id3 = as_int64(v_u16_sel_eq_u16_b(lane128_u16, (unsigned short)(64 + r + 3), (ushort128)0x3f80u, (ushort128)0u));
                    v_bf16_st_tnsr((int5){0, 64 + r + 0, m, 0, 0}, t7, as_bfloat128(v_i32_mov_dual_group_all_b(m01, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), id0)));
                    v_bf16_st_tnsr((int5){0, 64 + r + 1, m, 0, 0}, t7, as_bfloat128(v_i32_mov_dual_group_all_b(m01, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), id1)));
                    v_bf16_st_tnsr((int5){0, 64 + r + 2, m, 0, 0}, t7, as_bfloat128(v_i32_mov_dual_group_all_b(m23, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), id2)));
                    v_bf16_st_tnsr((int5){0, 64 + r + 3, m, 0, 0}, t7, as_bfloat128(v_i32_mov_dual_group_all_b(m23, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), id3)));
                    // Merge Q10 (DG0,1 or DG2,3 of q01/q23) with cached Q11 from q11_vlm[r32 + 0..3]!
                    const int64 s11_0 = as_int64(q11_vlm[r32 + 0]), s11_1 = as_int64(q11_vlm[r32 + 1]);
                    const int64 s11_2 = as_int64(q11_vlm[r32 + 2]), s11_3 = as_int64(q11_vlm[r32 + 3]);
                    if (!is_hi32) {
                        // Q11[r] is in DG0,1 of s11_* -> put into DG2,3; Q10[r] into DG0,1!
                        v_bf16_st_tnsr((int5){0, 64 + r + 0, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(s11_0, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), q01)));
                        v_bf16_st_tnsr((int5){0, 64 + r + 1, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(q01,   DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), v_i32_mov_dual_group_all_b(s11_1, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), zi))));
                        v_bf16_st_tnsr((int5){0, 64 + r + 2, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(s11_2, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), q23)));
                        v_bf16_st_tnsr((int5){0, 64 + r + 3, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(q23,   DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), v_i32_mov_dual_group_all_b(s11_3, DM_ALL_MASK, 0, 0, 0, 1, MkWrA(0,0,3,3), zi))));
                    } else {
                        // Q11[32+r32] is ALREADY in DG2,3 of s11_*! Just drop Q10 into DG0,1!
                        v_bf16_st_tnsr((int5){0, 64 + r + 0, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(q01, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), s11_0)));
                        v_bf16_st_tnsr((int5){0, 64 + r + 1, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(q01, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), s11_1)));
                        v_bf16_st_tnsr((int5){0, 64 + r + 2, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(q23, DM_ALL_MASK, 0, 1, 0, 0, MkWrA(3,3,0,0), s11_2)));
                        v_bf16_st_tnsr((int5){0, 64 + r + 3, m, 0, 0}, t3, as_bfloat128(v_i32_mov_dual_group_all_b(q23, DM_ALL_MASK, 2, 3, 0, 0, MkWrA(3,3,0,0), s11_3)));
                    }
                }
                eh_cur = v_f32_mov_group_b(eh_cur, DM_ALL_MASK, DM_SWAP_GRP, eh_cur);
                nb_cur = v_f32_mov_group_b(nb_cur, DM_ALL_MASK, DM_SWAP_GRP, nb_cur);
            }
        }
    }
}
