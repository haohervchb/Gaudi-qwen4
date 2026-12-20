// SPDX-License-Identifier: Apache-2.0
// Prefill v9/v10 Direct-SCAL Gaudi2 TPC-C Kernel:
//   Rolling-SRAM FP8 4-Head ReLU-Sum + Optional Per-Query Normalization + Tile-Max -> Direct BF16/i16 `tile_sc`
//   (`opt_pf_v9_qsa_tilemax_sram.o` — V10 upgrade:
//    - Supports hardware MME `reluEn=1` (`mode_flags & 16`) removing 8x `max.f8_143` per 2 queries!
//    - Supports ANY multiple-of-256 `W_step` (including R1024_W5632/5120/3072/2560/2048 & R512_W8192/4096)!
//    - Prefetches `positions[t0_l .. t0_l+G-1]` cache lines into L1!)
//
// Tensors (4, dim 0 fastest):
//   0 dots_f8    F8   [W_step, 4, Bq]    (SRAM! W_step multiple of 256)
//   1 positions  I32  [Bq]               (HBM, < 0 => padded query)
//   2 q_inv      F32  [Bq]               (SRAM! per-query scale from qscale_sram; unread if (mode_flags & 15) == 0)
//   3 tile_sc    BF16 [NB_pad, N_tiles]  (HBM!)
// SRFs (4):
//   S0 int b0         (starting block index of this W-tile, multiple of 256)
//   S1 int tile_off   (starting tile index = tok0 / G)
//   S2 int G          (tile size: 32, 64, or 128)
//   S3 int mode_flags (bits[3:0] = norm_mode [0=raw, 1..3=norm]; bit 4 = pre_relu [MME reluEn=1])
// Grid: dim 1 = idx in [0 .. (Bq / G) * (W_step / 256)) -> add_tpc(..., n_work, 24u).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ int   v9tm_nv[128];
__local__ int   v9tm_lt[128];
__local__ float v9tm_qi[128];

static inline void v9tm_populate_u(tensor positions, tensor q_inv, int t0_l, int G, int norm_mode) {
    int nv_i = 0;
    #pragma clang loop unroll(disable)
    for (int lt = 0; lt < G; ++lt) {
        const int r = t0_l + lt;
        const int p = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, positions));
        if (p >= 0) {
            v9tm_nv[nv_i] = (p + 1) >> 2;
            v9tm_lt[nv_i] = r;
            if (norm_mode != 0) {
                v9tm_qi[nv_i] = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, q_inv));
            }
            ++nv_i;
        }
    }
}

void main(tensor dots_f8, tensor positions, tensor q_inv, tensor tile_sc,
          int b0, int tile_off, int G, int mode_flags) {
    cache_invalidate(SW_D);

    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int norm_mode = mode_flags & 15;
    const int pre_relu  = (mode_flags >> 4) & 1;
    const int W_step    = get_dim_size(dots_f8, 0);
    const int NB_pad    = get_dim_size(tile_sc, 0);
    const int nb_grp    = W_step >> 8;

    const minifloat256 zf8   = (minifloat256)0;
    const bfloat128    zbf   = (bfloat128)0;
    const bfloat128    n1_bf = (bfloat128)(-1.0f);
    const bfloat128    inv_v = as_bfloat128((short128)(-1));
    const short128     max_s = (short128)0x7F7F;
    const short128     z_s   = (short128)0;
    const short128     m1_s  = (short128)(-1);
    const ushort128    lid16 = read_lane_id_2b_b();

    // Compute initial (u, bg) once without division (works for ANY W_step multiple of 256!)
    int u  = 0;
    int bg = start[1];
    #pragma clang loop unroll(disable)
    while (bg >= nb_grp) {
        bg -= nb_grp;
        ++u;
    }

    int cached_u = -1;
    int populated_u = -1;
    int n_val = 0, min_nv = 0, max_nv = 0;

    #pragma clang loop unroll(disable)
    for (int idx = start[1]; idx < end[1]; ++idx) {
        const int U    = tile_off + u;
        const int t0_l = u * G;
        const int b0_l = bg << 8;
        const int b0_g = b0 + b0_l;

        if (b0_g < NB_pad) {
            if (u != cached_u) {
                cached_u = u;
                n_val = 0;
                int min_p = 0x3fffffff;
                int max_p = -1;
                prefetch((__global__ void*)gen_addr((int5){t0_l, 0, 0, 0, 0}, positions));
                if (G > 64) {
                    prefetch((__global__ void*)gen_addr((int5){t0_l + 64, 0, 0, 0, 0}, positions));
                }
                // 8-way unrolled branchless positions scan (~10x faster than scalar loop!)
                // Exact: (p + 1) >> 2 is monotonically non-decreasing for all p >= 0.
                #pragma clang loop unroll(disable)
                for (int lt = 0; lt < G; lt += 8) {
                    const int r = t0_l + lt;
                    const int p0 = s_i32_ld_g((__global__ int*)gen_addr((int5){r + 0, 0, 0, 0, 0}, positions));
                    const int p1 = s_i32_ld_g((__global__ int*)gen_addr((int5){r + 1, 0, 0, 0, 0}, positions));
                    const int p2 = s_i32_ld_g((__global__ int*)gen_addr((int5){r + 2, 0, 0, 0, 0}, positions));
                    const int p3 = s_i32_ld_g((__global__ int*)gen_addr((int5){r + 3, 0, 0, 0, 0}, positions));
                    const int p4 = s_i32_ld_g((__global__ int*)gen_addr((int5){r + 4, 0, 0, 0, 0}, positions));
                    const int p5 = s_i32_ld_g((__global__ int*)gen_addr((int5){r + 5, 0, 0, 0, 0}, positions));
                    const int p6 = s_i32_ld_g((__global__ int*)gen_addr((int5){r + 6, 0, 0, 0, 0}, positions));
                    const int p7 = s_i32_ld_g((__global__ int*)gen_addr((int5){r + 7, 0, 0, 0, 0}, positions));
                    if ((p0 | p1 | p2 | p3 | p4 | p5 | p6 | p7) >= 0) {
                        const int lo01 = (p0 < p1) ? p0 : p1, hi01 = (p0 > p1) ? p0 : p1;
                        const int lo23 = (p2 < p3) ? p2 : p3, hi23 = (p2 > p3) ? p2 : p3;
                        const int lo45 = (p4 < p5) ? p4 : p5, hi45 = (p4 > p5) ? p4 : p5;
                        const int lo67 = (p6 < p7) ? p6 : p7, hi67 = (p6 > p7) ? p6 : p7;
                        const int lo03 = (lo01 < lo23) ? lo01 : lo23, hi03 = (hi01 > hi23) ? hi01 : hi23;
                        const int lo47 = (lo45 < lo67) ? lo45 : lo67, hi47 = (hi45 > hi67) ? hi45 : hi67;
                        const int lo = (lo03 < lo47) ? lo03 : lo47;
                        const int hi = (hi03 > hi47) ? hi03 : hi47;
                        if (lo < min_p) min_p = lo;
                        if (hi > max_p) max_p = hi;
                        n_val += 8;
                    } else {
                        if (p0 >= 0) { if (p0 < min_p) min_p = p0; if (p0 > max_p) max_p = p0; ++n_val; }
                        if (p1 >= 0) { if (p1 < min_p) min_p = p1; if (p1 > max_p) max_p = p1; ++n_val; }
                        if (p2 >= 0) { if (p2 < min_p) min_p = p2; if (p2 > max_p) max_p = p2; ++n_val; }
                        if (p3 >= 0) { if (p3 < min_p) min_p = p3; if (p3 > max_p) max_p = p3; ++n_val; }
                        if (p4 >= 0) { if (p4 < min_p) min_p = p4; if (p4 > max_p) max_p = p4; ++n_val; }
                        if (p5 >= 0) { if (p5 < min_p) min_p = p5; if (p5 > max_p) max_p = p5; ++n_val; }
                        if (p6 >= 0) { if (p6 < min_p) min_p = p6; if (p6 > max_p) max_p = p6; ++n_val; }
                        if (p7 >= 0) { if (p7 < min_p) min_p = p7; if (p7 > max_p) max_p = p7; ++n_val; }
                    }
                }
                min_nv = (n_val > 0) ? ((min_p + 1) >> 2) : 0x3fffffff;
                max_nv = (n_val > 0) ? ((max_p + 1) >> 2) : 0;
            }

            if (n_val == 0 || b0_g >= max_nv) {
                v_bf16_st_tnsr((int5){b0_g +   0, U, 0, 0, 0}, tile_sc, inv_v);
                v_bf16_st_tnsr((int5){b0_g + 128, U, 0, 0, 0}, tile_sc, inv_v);
            } else if (b0_g + 256 <= min_nv) {
                bfloat128 m_lo = zbf, m_hi = zbf;
                if (norm_mode == 0) {
                    if (n_val == G) {
                        bfloat128 m_lo2 = zbf, m_hi2 = zbf;
                        int5 c0a = (int5){b0_l, 0, t0_l + 0, 0, 0};
                        int5 c1a = (int5){b0_l, 1, t0_l + 0, 0, 0};
                        int5 c2a = (int5){b0_l, 2, t0_l + 0, 0, 0};
                        int5 c3a = (int5){b0_l, 3, t0_l + 0, 0, 0};
                        int5 c0b = (int5){b0_l, 0, t0_l + 1, 0, 0};
                        int5 c1b = (int5){b0_l, 1, t0_l + 1, 0, 0};
                        int5 c2b = (int5){b0_l, 2, t0_l + 1, 0, 0};
                        int5 c3b = (int5){b0_l, 3, t0_l + 1, 0, 0};
                        if (pre_relu) {
                            // Hardware MME reluEn=1: 4-query unrolled (24-25 cyc / 2q = VPU peak!)
                            #pragma clang loop unroll(disable)
                            for (int k = 0; k < G; k += 4) {
                                const bfloat256 a0  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c0a, dots_f8), SW_LINEAR); c0a[2] += 2;
                                const bfloat256 a1  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c1a, dots_f8), SW_LINEAR); c1a[2] += 2;
                                const bfloat256 a2  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c2a, dots_f8), SW_LINEAR); c2a[2] += 2;
                                const bfloat256 a3  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c3a, dots_f8), SW_LINEAR); c3a[2] += 2;
                                const bfloat256 b0v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c0b, dots_f8), SW_LINEAR); c0b[2] += 2;
                                const bfloat256 b1v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c1b, dots_f8), SW_LINEAR); c1b[2] += 2;
                                const bfloat256 b2v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c2b, dots_f8), SW_LINEAR); c2b[2] += 2;
                                const bfloat256 b3v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c3b, dots_f8), SW_LINEAR); c3b[2] += 2;
                                const bfloat128 s0a = a0.v1 + a1.v1, s2a = a2.v1 + a3.v1;
                                const bfloat128 s1a = a0.v2 + a1.v2, s3a = a2.v2 + a3.v2;
                                const bfloat128 s0b = b0v.v1 + b1v.v1, s2b = b2v.v1 + b3v.v1;
                                const bfloat128 s1b = b0v.v2 + b1v.v2, s3b = b2v.v2 + b3v.v2;
                                m_lo  = v_bf16_max_b(m_lo,  s0a + s2a);
                                m_hi  = v_bf16_max_b(m_hi,  s1a + s3a);
                                m_lo2 = v_bf16_max_b(m_lo2, s0b + s2b);
                                m_hi2 = v_bf16_max_b(m_hi2, s1b + s3b);

                                const bfloat256 c0  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c0a, dots_f8), SW_LINEAR); c0a[2] += 2;
                                const bfloat256 c1  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c1a, dots_f8), SW_LINEAR); c1a[2] += 2;
                                const bfloat256 c2  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c2a, dots_f8), SW_LINEAR); c2a[2] += 2;
                                const bfloat256 c3  = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c3a, dots_f8), SW_LINEAR); c3a[2] += 2;
                                const bfloat256 d0v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c0b, dots_f8), SW_LINEAR); c0b[2] += 2;
                                const bfloat256 d1v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c1b, dots_f8), SW_LINEAR); c1b[2] += 2;
                                const bfloat256 d2v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c2b, dots_f8), SW_LINEAR); c2b[2] += 2;
                                const bfloat256 d3v = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(c3b, dots_f8), SW_LINEAR); c3b[2] += 2;
                                const bfloat128 s0c = c0.v1 + c1.v1, s2c = c2.v1 + c3.v1;
                                const bfloat128 s1c = c0.v2 + c1.v2, s3c = c2.v2 + c3.v2;
                                const bfloat128 s0d = d0v.v1 + d1v.v1, s2d = d2v.v1 + d3v.v1;
                                const bfloat128 s1d = d0v.v2 + d1v.v2, s3d = d2v.v2 + d3v.v2;
                                m_lo  = v_bf16_max_b(m_lo,  s0c + s2c);
                                m_hi  = v_bf16_max_b(m_hi,  s1c + s3c);
                                m_lo2 = v_bf16_max_b(m_lo2, s0d + s2d);
                                m_hi2 = v_bf16_max_b(m_hi2, s1d + s3d);
                            }
                        } else {
                            #pragma clang loop unroll(disable)
                            for (int k = 0; k < G; k += 2) {
                                const bfloat256 a0 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(c0a, dots_f8), zf8), SW_LINEAR); c0a[2] += 2;
                                const bfloat256 a1 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(c1a, dots_f8), zf8), SW_LINEAR); c1a[2] += 2;
                                const bfloat256 a2 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(c2a, dots_f8), zf8), SW_LINEAR); c2a[2] += 2;
                                const bfloat256 a3 = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(c3a, dots_f8), zf8), SW_LINEAR); c3a[2] += 2;
                                const bfloat256 b0v = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(c0b, dots_f8), zf8), SW_LINEAR); c0b[2] += 2;
                                const bfloat256 b1v = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(c1b, dots_f8), zf8), SW_LINEAR); c1b[2] += 2;
                                const bfloat256 b2v = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(c2b, dots_f8), zf8), SW_LINEAR); c2b[2] += 2;
                                const bfloat256 b3v = convert_minifloat256_to_bfloat256(v_f8_max_b(v_f8_ld_tnsr_b(c3b, dots_f8), zf8), SW_LINEAR); c3b[2] += 2;
                                const bfloat128 s0a = a0.v1 + a1.v1, s2a = a2.v1 + a3.v1;
                                const bfloat128 s1a = a0.v2 + a1.v2, s3a = a2.v2 + a3.v2;
                                const bfloat128 s0b = b0v.v1 + b1v.v1, s2b = b2v.v1 + b3v.v1;
                                const bfloat128 s1b = b0v.v2 + b1v.v2, s3b = b2v.v2 + b3v.v2;
                                m_lo  = v_bf16_max_b(m_lo,  s0a + s2a);
                                m_hi  = v_bf16_max_b(m_hi,  s1a + s3a);
                                m_lo2 = v_bf16_max_b(m_lo2, s0b + s2b);
                                m_hi2 = v_bf16_max_b(m_hi2, s1b + s3b);
                            }
                        }
                        m_lo = v_bf16_max_b(m_lo, m_lo2);
                        m_hi = v_bf16_max_b(m_hi, m_hi2);
                    } else {
                        if (populated_u != u) { v9tm_populate_u(positions, q_inv, t0_l, G, 0); populated_u = u; }
                        #pragma clang loop unroll(disable)
                        for (int k = 0; k < n_val; ++k) {
                            const int r = v9tm_lt[k];
                            minifloat256 f0 = v_f8_ld_tnsr_b((int5){b0_l, 0, r, 0, 0}, dots_f8);
                            minifloat256 f1 = v_f8_ld_tnsr_b((int5){b0_l, 1, r, 0, 0}, dots_f8);
                            minifloat256 f2 = v_f8_ld_tnsr_b((int5){b0_l, 2, r, 0, 0}, dots_f8);
                            minifloat256 f3 = v_f8_ld_tnsr_b((int5){b0_l, 3, r, 0, 0}, dots_f8);
                            if (!pre_relu) {
                                f0 = v_f8_max_b(f0, zf8); f1 = v_f8_max_b(f1, zf8);
                                f2 = v_f8_max_b(f2, zf8); f3 = v_f8_max_b(f3, zf8);
                            }
                            const bfloat256 b0v = convert_minifloat256_to_bfloat256(f0, SW_LINEAR);
                            const bfloat256 b1v = convert_minifloat256_to_bfloat256(f1, SW_LINEAR);
                            const bfloat256 b2v = convert_minifloat256_to_bfloat256(f2, SW_LINEAR);
                            const bfloat256 b3v = convert_minifloat256_to_bfloat256(f3, SW_LINEAR);
                            m_lo = v_bf16_max_b(m_lo, (b0v.v1 + b1v.v1) + (b2v.v1 + b3v.v1));
                            m_hi = v_bf16_max_b(m_hi, (b0v.v2 + b1v.v2) + (b2v.v2 + b3v.v2));
                        }
                    }
                } else {
                    if (populated_u != u) { v9tm_populate_u(positions, q_inv, t0_l, G, norm_mode); populated_u = u; }
                    if (n_val == G) {
                        bfloat128 m_lo2 = zbf, m_hi2 = zbf;
                        int5 c0a = (int5){b0_l, 0, t0_l + 0, 0, 0};
                        int5 c1a = (int5){b0_l, 1, t0_l + 0, 0, 0};
                        int5 c2a = (int5){b0_l, 2, t0_l + 0, 0, 0};
                        int5 c3a = (int5){b0_l, 3, t0_l + 0, 0, 0};
                        int5 c0b = (int5){b0_l, 0, t0_l + 1, 0, 0};
                        int5 c1b = (int5){b0_l, 1, t0_l + 1, 0, 0};
                        int5 c2b = (int5){b0_l, 2, t0_l + 1, 0, 0};
                        int5 c3b = (int5){b0_l, 3, t0_l + 1, 0, 0};
                        #pragma clang loop unroll(disable)
                        for (int k = 0; k < G; k += 2) {
                            const bf16 qsa = (bf16)v9tm_qi[k + 0];
                            const bf16 qsb = (bf16)v9tm_qi[k + 1];
                            minifloat256 fa0 = v_f8_ld_tnsr_b(c0a, dots_f8); c0a[2] += 2;
                            minifloat256 fa1 = v_f8_ld_tnsr_b(c1a, dots_f8); c1a[2] += 2;
                            minifloat256 fa2 = v_f8_ld_tnsr_b(c2a, dots_f8); c2a[2] += 2;
                            minifloat256 fa3 = v_f8_ld_tnsr_b(c3a, dots_f8); c3a[2] += 2;
                            minifloat256 fb0 = v_f8_ld_tnsr_b(c0b, dots_f8); c0b[2] += 2;
                            minifloat256 fb1 = v_f8_ld_tnsr_b(c1b, dots_f8); c1b[2] += 2;
                            minifloat256 fb2 = v_f8_ld_tnsr_b(c2b, dots_f8); c2b[2] += 2;
                            minifloat256 fb3 = v_f8_ld_tnsr_b(c3b, dots_f8); c3b[2] += 2;
                            if (!pre_relu) {
                                fa0 = v_f8_max_b(fa0, zf8); fa1 = v_f8_max_b(fa1, zf8);
                                fa2 = v_f8_max_b(fa2, zf8); fa3 = v_f8_max_b(fa3, zf8);
                                fb0 = v_f8_max_b(fb0, zf8); fb1 = v_f8_max_b(fb1, zf8);
                                fb2 = v_f8_max_b(fb2, zf8); fb3 = v_f8_max_b(fb3, zf8);
                            }
                            const bfloat256 a0 = convert_minifloat256_to_bfloat256(fa0, SW_LINEAR);
                            const bfloat256 a1 = convert_minifloat256_to_bfloat256(fa1, SW_LINEAR);
                            const bfloat256 a2 = convert_minifloat256_to_bfloat256(fa2, SW_LINEAR);
                            const bfloat256 a3 = convert_minifloat256_to_bfloat256(fa3, SW_LINEAR);
                            const bfloat256 b0v = convert_minifloat256_to_bfloat256(fb0, SW_LINEAR);
                            const bfloat256 b1v = convert_minifloat256_to_bfloat256(fb1, SW_LINEAR);
                            const bfloat256 b2v = convert_minifloat256_to_bfloat256(fb2, SW_LINEAR);
                            const bfloat256 b3v = convert_minifloat256_to_bfloat256(fb3, SW_LINEAR);
                            const bfloat128 s0a = a0.v1 + a1.v1, s2a = a2.v1 + a3.v1;
                            const bfloat128 s1a = a0.v2 + a1.v2, s3a = a2.v2 + a3.v2;
                            const bfloat128 s0b = b0v.v1 + b1v.v1, s2b = b2v.v1 + b3v.v1;
                            const bfloat128 s1b = b0v.v2 + b1v.v2, s3b = b2v.v2 + b3v.v2;
                            m_lo  = v_bf16_max_b(m_lo,  v_bf16_mul_b(s0a + s2a, qsa));
                            m_hi  = v_bf16_max_b(m_hi,  v_bf16_mul_b(s1a + s3a, qsa));
                            m_lo2 = v_bf16_max_b(m_lo2, v_bf16_mul_b(s0b + s2b, qsb));
                            m_hi2 = v_bf16_max_b(m_hi2, v_bf16_mul_b(s1b + s3b, qsb));
                        }
                        m_lo = v_bf16_max_b(m_lo, m_lo2);
                        m_hi = v_bf16_max_b(m_hi, m_hi2);
                    } else {
                        #pragma clang loop unroll(disable)
                        for (int k = 0; k < n_val; ++k) {
                            const int r = v9tm_lt[k];
                            const bf16 qs = (bf16)v9tm_qi[k];
                            minifloat256 f0 = v_f8_ld_tnsr_b((int5){b0_l, 0, r, 0, 0}, dots_f8);
                            minifloat256 f1 = v_f8_ld_tnsr_b((int5){b0_l, 1, r, 0, 0}, dots_f8);
                            minifloat256 f2 = v_f8_ld_tnsr_b((int5){b0_l, 2, r, 0, 0}, dots_f8);
                            minifloat256 f3 = v_f8_ld_tnsr_b((int5){b0_l, 3, r, 0, 0}, dots_f8);
                            if (!pre_relu) {
                                f0 = v_f8_max_b(f0, zf8); f1 = v_f8_max_b(f1, zf8);
                                f2 = v_f8_max_b(f2, zf8); f3 = v_f8_max_b(f3, zf8);
                            }
                            const bfloat256 b0v = convert_minifloat256_to_bfloat256(f0, SW_LINEAR);
                            const bfloat256 b1v = convert_minifloat256_to_bfloat256(f1, SW_LINEAR);
                            const bfloat256 b2v = convert_minifloat256_to_bfloat256(f2, SW_LINEAR);
                            const bfloat256 b3v = convert_minifloat256_to_bfloat256(f3, SW_LINEAR);
                            m_lo = v_bf16_max_b(m_lo, v_bf16_mul_b((b0v.v1 + b1v.v1) + (b2v.v1 + b3v.v1), qs));
                            m_hi = v_bf16_max_b(m_hi, v_bf16_mul_b((b0v.v2 + b1v.v2) + (b2v.v2 + b3v.v2), qs));
                        }
                    }
                }
                const short128 o_lo = v_i16_min_b(as_short128(m_lo), max_s);
                const short128 o_hi = v_i16_min_b(as_short128(m_hi), max_s);
                v_bf16_st_tnsr((int5){b0_g +   0, U, 0, 0, 0}, tile_sc, as_bfloat128(o_lo));
                v_bf16_st_tnsr((int5){b0_g + 128, U, 0, 0, 0}, tile_sc, as_bfloat128(o_hi));
            } else {
                // Boundary 256-block chunk: causal-mask per query!
                if (populated_u != u) { v9tm_populate_u(positions, q_inv, t0_l, G, norm_mode); populated_u = u; }
                bfloat128 m_lo = n1_bf, m_hi = n1_bf;
                #pragma clang loop unroll(disable)
                for (int k = 0; k < n_val; ++k) {
                    const int nv = v9tm_nv[k];
                    if (b0_g >= nv) continue;
                    const int r = v9tm_lt[k];
                    minifloat256 f0 = v_f8_ld_tnsr_b((int5){b0_l, 0, r, 0, 0}, dots_f8);
                    minifloat256 f1 = v_f8_ld_tnsr_b((int5){b0_l, 1, r, 0, 0}, dots_f8);
                    minifloat256 f2 = v_f8_ld_tnsr_b((int5){b0_l, 2, r, 0, 0}, dots_f8);
                    minifloat256 f3 = v_f8_ld_tnsr_b((int5){b0_l, 3, r, 0, 0}, dots_f8);
                    if (!pre_relu) {
                        f0 = v_f8_max_b(f0, zf8); f1 = v_f8_max_b(f1, zf8);
                        f2 = v_f8_max_b(f2, zf8); f3 = v_f8_max_b(f3, zf8);
                    }
                    const bfloat256 b0v = convert_minifloat256_to_bfloat256(f0, SW_LINEAR);
                    const bfloat256 b1v = convert_minifloat256_to_bfloat256(f1, SW_LINEAR);
                    const bfloat256 b2v = convert_minifloat256_to_bfloat256(f2, SW_LINEAR);
                    const bfloat256 b3v = convert_minifloat256_to_bfloat256(f3, SW_LINEAR);
                    bfloat128 slo = (b0v.v1 + b1v.v1) + (b2v.v1 + b3v.v1);
                    bfloat128 shi = (b0v.v2 + b1v.v2) + (b2v.v2 + b3v.v2);
                    if (norm_mode != 0) {
                        const bf16 qs = (bf16)v9tm_qi[k];
                        slo = v_bf16_mul_b(slo, qs);
                        shi = v_bf16_mul_b(shi, qs);
                    }
                    const int rem_k = nv - b0_g;
                    if (rem_k < 128) {
                        slo = v_bf16_mov_vb(slo, 0, n1_bf, v_u16_cmp_less_b(lid16, (unsigned short)rem_k), 0);
                        shi = n1_bf;
                    } else if (rem_k < 256) {
                        shi = v_bf16_mov_vb(shi, 0, n1_bf, v_u16_cmp_less_b(lid16, (unsigned short)(rem_k - 128)), 0);
                    }
                    m_lo = v_bf16_max_b(m_lo, slo);
                    m_hi = v_bf16_max_b(m_hi, shi);
                }
                const short128 r_lo = as_short128(m_lo);
                const short128 r_hi = as_short128(m_hi);
                const short128 o_lo = v_i16_sel_less_i16_b(r_lo, z_s, m1_s, v_i16_min_b(r_lo, max_s));
                const short128 o_hi = v_i16_sel_less_i16_b(r_hi, z_s, m1_s, v_i16_min_b(r_hi, max_s));
                v_bf16_st_tnsr((int5){b0_g +   0, U, 0, 0, 0}, tile_sc, as_bfloat128(o_lo));
                v_bf16_st_tnsr((int5){b0_g + 128, U, 0, 0, 0}, tile_sc, as_bfloat128(o_hi));
            }
        }

        if (++bg == nb_grp) {
            bg = 0;
            ++u;
        }
    }
}
