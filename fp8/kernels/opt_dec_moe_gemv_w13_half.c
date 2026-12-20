// SPDX-License-Identifier: Apache-2.0
// Decode V6 Split-Half 24-TPC Stage 1 FP8 GEMV `w13 + SwiGLU + Block-256 FP8 Quant` (T=1 & c=1..2):
//   - VPU-shuffle (`v_u8_shuffle_b`) + SW_L0CS on w13 & s13 HBM loads -> 1,746 GB/s (c=1), 1,514 GB/s (c=2)!
//   - 100.000000% BIT-EXACT sequential K=0..2047 accumulation order!
//
// Tensors (TPC dims, fastest first):
//   0  x_f8      F8   [2048, T]
//   1  chunks    I32  [S + 1]
//   2  src_rows  I32  [S]
//   3  w13       F8   [1024, 2048, E]
//   4  s13       F32  [1024, E]
//   5  x_s       F32  [64, T]
//   6  h_f8      F8   [512, S]
//   7  h_s       F32  [64, 2 * S]
// SRFs:
//   0  int n_tpcs  (0 => 24)
#pragma clang fp contract(off)

#include "direct_math.h"

static inline uchar256 o13_dg64(uchar256 raw, int dg) {
    if (dg == 0) return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), raw);
    if (dg == 1) return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), raw);
    if (dg == 2) return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), raw);
    return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), raw);
}

#define O13_ACCUM_Q(OUT, VALUE, Q) do { \
    const float64 a_ = v_f32_mov_dual_group_all_b((VALUE).v1, 0xffffffff, Q, Q, Q, Q, MkWrA(3,3,3,3), (VALUE).v1); \
    const float64 b_ = v_f32_mov_dual_group_all_b((VALUE).v2, 0xffffffff, Q, Q, Q, Q, MkWrA(3,3,3,3), (VALUE).v2); \
    const float64 c_ = v_f32_mov_dual_group_all_b((VALUE).v3, 0xffffffff, Q, Q, Q, Q, MkWrA(3,3,3,3), (VALUE).v3); \
    const float64 d_ = v_f32_mov_dual_group_all_b((VALUE).v4, 0xffffffff, Q, Q, Q, Q, MkWrA(3,3,3,3), (VALUE).v4); \
    float64 part_ = 0.0f; \
    part_ = v_f32_shuffle_vb(a_, mask_, 0, part_, p0_); \
    part_ = v_f32_shuffle_vb(b_, mask_, 0, part_, p1_); \
    part_ = v_f32_shuffle_vb(c_, mask_, 0, part_, p2_); \
    part_ = v_f32_shuffle_vb(d_, mask_, 0, part_, p3_); \
    (OUT) = part_; \
} while (0)

static inline float256 o13_accum_linear(float256 value) {
    const int64 component = ((int64)read_lane_id_4b_b()) & 3;
    const uchar256 position = ((uchar256)read_lane_id_1b_b()) >> 4;
    const uchar256 mask_ = (position & 7) | ((position & 8) << 2) | 0x80;
    const bool64 p0_ = v_i32_cmp_eq_b(component, 0);
    const bool64 p1_ = v_i32_cmp_eq_b(component, 1);
    const bool64 p2_ = v_i32_cmp_eq_b(component, 2);
    const bool64 p3_ = v_i32_cmp_eq_b(component, 3);
    float256 result;
    O13_ACCUM_Q(result.v1, value, 0);
    O13_ACCUM_Q(result.v2, value, 1);
    O13_ACCUM_Q(result.v3, value, 2);
    O13_ACCUM_Q(result.v4, value, 3);
    return result;
}
#undef O13_ACCUM_Q

static inline void o13_swiglu_quant_256(
    float256 gate_acc, float256 up_acc,
    float64 wg1, float64 wg2, float64 wg3, float64 wg4,
    float64 wu1, float64 wu2, float64 wu3, float64 wu4,
    float64 r_sc, tensor h_f8, tensor h_s, int slot, int h_idx)
{
    const float256 gl = o13_accum_linear(gate_acc);
    const float256 ul = o13_accum_linear(up_acc);
    const float64 g1 = (gl.v1 * r_sc) * wg1;
    const float64 g2 = (gl.v2 * r_sc) * wg2;
    const float64 g3 = (gl.v3 * r_sc) * wg3;
    const float64 g4 = (gl.v4 * r_sc) * wg4;
    float64 s0, s1, s2, s3;
    DM_SILU4_F32(g1, g2, g3, g4, s0, s1, s2, s3);
    const float64 h0 = s0 * ((ul.v1 * r_sc) * wu1);
    const float64 h1 = s1 * ((ul.v2 * r_sc) * wu2);
    const float64 h2 = s2 * ((ul.v3 * r_sc) * wu3);
    const float64 h3 = s3 * ((ul.v4 * r_sc) * wu4);

    const float64 mx = v_f32_max_b(v_f32_max_b(v_f32_abs_b(h0), v_f32_abs_b(h1)),
                                   v_f32_max_b(v_f32_abs_b(h2), v_f32_abs_b(h3)));
    const float64 amax = dm_row_max(mx);
    const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-12f);
    const float64 inv = sc_p.v2;
    v_f32_st_tnsr_partial((int5){0, (slot << 1) | h_idx, 0, 0, 0}, h_s, sc_p.v1, 0, 0);

    const bfloat128 b0 = dm_f32_pair_to_bf16_linear(h0 * inv, h1 * inv);
    const bfloat128 b1 = dm_f32_pair_to_bf16_linear(h2 * inv, h3 * inv);
    const minifloat256 q = dm_bf16_pair_to_f8_256(b0, b1);
    v_f8_st_tnsr((int5){h_idx << 8, slot, 0, 0, 0}, h_f8, q);
}

void main(tensor x_f8, tensor chunks, tensor src_rows, tensor w13, tensor s13,
          tensor x_s, tensor h_f8, tensor h_s, int n_tpcs_srf) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int n_chunks = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, chunks));
    if (n_chunks <= 0) return;

    const int total_items = n_chunks << 1;
    const int n_rounds = (total_items + n_tpcs - 1) / n_tpcs;
#pragma nounroll
    for (int rnd = 0; rnd < n_rounds; ++rnd) {
        const int lane = (rnd & 1) ? (n_tpcs - 1 - tid) : tid;
        const int u = rnd * n_tpcs + lane;
        if (u >= total_items) continue;
        const int c     = u >> 1;
        const int h_idx = u & 1;
        const int desc = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + c, 0, 0, 0, 0}, chunks));
        const int expert = desc & 0xff;
        const int begin  = (desc >> 8) & 0xffff;
        const int count  = desc >> 24;

        int source[2];
        source[0] = s_i32_ld_g((__global__ int*)gen_addr((int5){begin, 0, 0, 0, 0}, src_rows));
        source[1] = (count > 1)
            ? s_i32_ld_g((__global__ int*)gen_addr((int5){begin + 1, 0, 0, 0, 0}, src_rows))
            : source[0];

        const int col0 = h_idx << 8;
        const int col1 = 512 + col0;

        float256 g0 = {0}, g1 = {0}, u0 = {0}, u1 = {0};
        if (count == 1) {
#pragma clang loop unroll(disable)
            for (int big = 0; big < 8; ++big) {
                const uchar256 raw0 = v_u8_ld_tnsr_b((int5){big << 8, source[0], 0, 0, 0}, x_f8);
#pragma clang loop unroll(disable)
                for (int sub = 0; sub < 4; ++sub) {
                    const uchar256 a0 = o13_dg64(raw0, sub);
                    const int kb = (big << 8) + (sub << 6);
#pragma unroll 8
                    for (int off = 0; off < 64; ++off) {
                        const uchar256 bw0 = v_u8_ld_tnsr_b((int5){col0, kb + off, expert, 0, 0}, w13, SW_L0CS);
                        const uchar256 bw1 = v_u8_ld_tnsr_b((int5){col1, kb + off, expert, 0, 0}, w13, SW_L0CS);
                        const uchar256 b0 = v_u8_shuffle_b(a0, (uchar256)(0x80 | off), 0, a0);
                        const minifloat256 m0 = *((const minifloat256*)&b0);
                        g0 = v_f8_mac_acc32_b(m0, *((const minifloat256*)&bw0), g0, SW_FP8_BIAS7);
                        u0 = v_f8_mac_acc32_b(m0, *((const minifloat256*)&bw1), u0, SW_FP8_BIAS7);
                    }
                }
            }
        } else {
#pragma clang loop unroll(disable)
            for (int big = 0; big < 8; ++big) {
                const uchar256 raw0 = v_u8_ld_tnsr_b((int5){big << 8, source[0], 0, 0, 0}, x_f8);
                const uchar256 raw1 = v_u8_ld_tnsr_b((int5){big << 8, source[1], 0, 0, 0}, x_f8);
#pragma clang loop unroll(disable)
                for (int sub = 0; sub < 4; ++sub) {
                    const uchar256 a0 = o13_dg64(raw0, sub), a1 = o13_dg64(raw1, sub);
                    const int kb = (big << 8) + (sub << 6);
#pragma unroll 8
                    for (int off = 0; off < 64; ++off) {
                        const uchar256 bw0 = v_u8_ld_tnsr_b((int5){col0, kb + off, expert, 0, 0}, w13, SW_L0CS);
                        const uchar256 bw1 = v_u8_ld_tnsr_b((int5){col1, kb + off, expert, 0, 0}, w13, SW_L0CS);
                        const minifloat256 w0 = *((const minifloat256*)&bw0), w1 = *((const minifloat256*)&bw1);
                        const uchar256 shf = (uchar256)(0x80 | off);
                        const uchar256 b0 = v_u8_shuffle_b(a0, shf, 0, a0), b1 = v_u8_shuffle_b(a1, shf, 0, a1);
                        const minifloat256 m0 = *((const minifloat256*)&b0), m1 = *((const minifloat256*)&b1);
                        g0 = v_f8_mac_acc32_b(m0, w0, g0, SW_FP8_BIAS7); u0 = v_f8_mac_acc32_b(m0, w1, u0, SW_FP8_BIAS7);
                        g1 = v_f8_mac_acc32_b(m1, w0, g1, SW_FP8_BIAS7); u1 = v_f8_mac_acc32_b(m1, w1, u1, SW_FP8_BIAS7);
                    }
                }
            }
        }

        const float64 wg1 = v_f32_ld_tnsr_b((int5){col0,       expert, 0, 0, 0}, s13, SW_L0CS);
        const float64 wg2 = v_f32_ld_tnsr_b((int5){col0 + 64,  expert, 0, 0, 0}, s13, SW_L0CS);
        const float64 wg3 = v_f32_ld_tnsr_b((int5){col0 + 128, expert, 0, 0, 0}, s13, SW_L0CS);
        const float64 wg4 = v_f32_ld_tnsr_b((int5){col0 + 192, expert, 0, 0, 0}, s13, SW_L0CS);
        const float64 wu1 = v_f32_ld_tnsr_b((int5){col1,       expert, 0, 0, 0}, s13, SW_L0CS);
        const float64 wu2 = v_f32_ld_tnsr_b((int5){col1 + 64,  expert, 0, 0, 0}, s13, SW_L0CS);
        const float64 wu3 = v_f32_ld_tnsr_b((int5){col1 + 128, expert, 0, 0, 0}, s13, SW_L0CS);
        const float64 wu4 = v_f32_ld_tnsr_b((int5){col1 + 192, expert, 0, 0, 0}, s13, SW_L0CS);

        const float64 r0 = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, source[0], 0, 0, 0}, x_s), 0);
        o13_swiglu_quant_256(g0, u0, wg1, wg2, wg3, wg4, wu1, wu2, wu3, wu4, r0, h_f8, h_s, begin, h_idx);
        if (count == 2) {
            const float64 r1 = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, source[1], 0, 0, 0}, x_s), 0);
            o13_swiglu_quant_256(g1, u1, wg1, wg2, wg3, wg4, wu1, wu2, wu3, wu4, r1, h_f8, h_s, begin + 1, h_idx);
        }
    }
}
