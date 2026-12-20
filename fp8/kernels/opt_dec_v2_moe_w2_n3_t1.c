// SPDX-License-Identifier: Apache-2.0
// Decode V6 T=1 24-TPC 3-Way N-Split MoE Stage 2 FP8 GEMV `w2 [2048, 512, E]`:
//   - VPU-shuffle (`v_u8_shuffle_b`) + SW_L0CS on w2 & s2 HBM loads!
//   - 512B-contiguous paired blocks (0,1), (3,4), (6,7) + single trailing block (2, 5)!
//   - 100.000000% BIT-EXACT to `opt_dec_moe_gemv_w2_b256.c`!
//
// Grid: 24 TPCs (tid = 0..23; c = tid / 3 in 0..7 [8 experts]; np = tid % 3 in 0..2):
//   - np = 0: pair (0,1) + single 2  (cols    0.. 767)
//   - np = 1: pair (3,4) + single 5  (cols  768..1535)
//   - np = 2: pair (6,7)             (cols 1536..2047)
//
// Tensors (6, dim 0 fastest):
//   0  h_f8     F8   [512, S]
//   1  chunks   I32  [S + 1]
//   2  w2       F8   [2048, 512, E]
//   3  s2       F32  [2048, E]
//   4  h_s      F32  [64, 2 * S]
//   5  out      F32  [2048, S]
// SRFs: none
#pragma clang fp contract(off)

#include "direct_math.h"

static inline uchar256 w2n_dg64(uchar256 raw, int dg) {
    if (dg == 0) return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), raw);
    if (dg == 1) return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), raw);
    if (dg == 2) return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), raw);
    return v_u8_mov_dual_group_all_b(raw, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), raw);
}

#define W2N_ACCUM_Q(OUT, VALUE, Q) do { \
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

static inline float256 w2n_accum_linear(float256 value) {
    const int64 component = ((int64)read_lane_id_4b_b()) & 3;
    const uchar256 position = ((uchar256)read_lane_id_1b_b()) >> 4;
    const uchar256 mask_ = (position & 7) | ((position & 8) << 2) | 0x80;
    const bool64 p0_ = v_i32_cmp_eq_b(component, 0);
    const bool64 p1_ = v_i32_cmp_eq_b(component, 1);
    const bool64 p2_ = v_i32_cmp_eq_b(component, 2);
    const bool64 p3_ = v_i32_cmp_eq_b(component, 3);
    float256 result;
    W2N_ACCUM_Q(result.v1, value, 0);
    W2N_ACCUM_Q(result.v2, value, 1);
    W2N_ACCUM_Q(result.v3, value, 2);
    W2N_ACCUM_Q(result.v4, value, 3);
    return result;
}
#undef W2N_ACCUM_Q

static inline void w2n_store_col(int col, int slot, int expert, float256 s_lo, float256 s_hi,
                                 float64 r0_lo, float64 r0_hi, tensor s2, tensor out) {
    float256 tot;
    tot.v1 = v_f32_mac_b(s_hi.v1, r0_hi, s_lo.v1 * r0_lo);
    tot.v2 = v_f32_mac_b(s_hi.v2, r0_hi, s_lo.v2 * r0_lo);
    tot.v3 = v_f32_mac_b(s_hi.v3, r0_hi, s_lo.v3 * r0_lo);
    tot.v4 = v_f32_mac_b(s_hi.v4, r0_hi, s_lo.v4 * r0_lo);
    const float256 lin = w2n_accum_linear(tot);
    v_f32_st_tnsr((int5){col,       slot, 0, 0, 0}, out, lin.v1 * v_f32_ld_tnsr_b((int5){col,       expert, 0, 0, 0}, s2, SW_L0CS));
    v_f32_st_tnsr((int5){col + 64,  slot, 0, 0, 0}, out, lin.v2 * v_f32_ld_tnsr_b((int5){col + 64,  expert, 0, 0, 0}, s2, SW_L0CS));
    v_f32_st_tnsr((int5){col + 128, slot, 0, 0, 0}, out, lin.v3 * v_f32_ld_tnsr_b((int5){col + 128, expert, 0, 0, 0}, s2, SW_L0CS));
    v_f32_st_tnsr((int5){col + 192, slot, 0, 0, 0}, out, lin.v4 * v_f32_ld_tnsr_b((int5){col + 192, expert, 0, 0, 0}, s2, SW_L0CS));
}

void main(tensor h_f8, tensor chunks, tensor w2, tensor s2, tensor h_s, tensor out) {
    const int tid = get_index_space_offset()[1];
    if (tid < 0 || tid >= 24) return;

    const int c  = (tid * 11) >> 5;
    const int np = tid - (c + (c << 1));
    const int desc   = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + c, 0, 0, 0, 0}, chunks));
    const int expert = desc & 0xff;
    const int slot   = (desc >> 8) & 0xffff;

    const uchar256 raw_lo = v_u8_ld_tnsr_b((int5){0,   slot, 0, 0, 0}, h_f8);
    const uchar256 raw_hi = v_u8_ld_tnsr_b((int5){256, slot, 0, 0, 0}, h_f8);
    const float64 r0_lo = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, (slot << 1) | 0, 0, 0, 0}, h_s), 0);
    const float64 r0_hi = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, (slot << 1) | 1, 0, 0, 0}, h_s), 0);

    const int blk_beg = (np == 0) ? 0 : ((np == 1) ? 3 : 6);
    const int has_3rd = (np != 2);

    // 1. Paired 512B-contiguous blocks (blk_beg, blk_beg + 1)
    {
        const int col0 = blk_beg << 8;
        const int col1 = col0 + 256;
        float256 s0_lo = {0}, s1_lo = {0}, s0_hi = {0}, s1_hi = {0};
#pragma clang loop unroll(disable)
        for (int sub = 0; sub < 4; ++sub) {
            const uchar256 a0 = w2n_dg64(raw_lo, sub);
            const int kb = sub << 6;
#pragma unroll 8
            for (int off = 0; off < 64; ++off) {
                const uchar256 bw0 = v_u8_ld_tnsr_b((int5){col0, kb + off, expert, 0, 0}, w2, SW_L0CS);
                const uchar256 bw1 = v_u8_ld_tnsr_b((int5){col1, kb + off, expert, 0, 0}, w2, SW_L0CS);
                const uchar256 b0 = v_u8_shuffle_b(a0, (uchar256)(0x80 | off), 0, a0);
                const minifloat256 m0 = *((const minifloat256*)&b0);
                s0_lo = v_f8_mac_acc32_b(m0, *((const minifloat256*)&bw0), s0_lo, SW_FP8_BIAS7);
                s1_lo = v_f8_mac_acc32_b(m0, *((const minifloat256*)&bw1), s1_lo, SW_FP8_BIAS7);
            }
        }
#pragma clang loop unroll(disable)
        for (int sub = 0; sub < 4; ++sub) {
            const uchar256 a0 = w2n_dg64(raw_hi, sub);
            const int kb = 256 + (sub << 6);
#pragma unroll 8
            for (int off = 0; off < 64; ++off) {
                const uchar256 bw0 = v_u8_ld_tnsr_b((int5){col0, kb + off, expert, 0, 0}, w2, SW_L0CS);
                const uchar256 bw1 = v_u8_ld_tnsr_b((int5){col1, kb + off, expert, 0, 0}, w2, SW_L0CS);
                const uchar256 b0 = v_u8_shuffle_b(a0, (uchar256)(0x80 | off), 0, a0);
                const minifloat256 m0 = *((const minifloat256*)&b0);
                s0_hi = v_f8_mac_acc32_b(m0, *((const minifloat256*)&bw0), s0_hi, SW_FP8_BIAS7);
                s1_hi = v_f8_mac_acc32_b(m0, *((const minifloat256*)&bw1), s1_hi, SW_FP8_BIAS7);
            }
        }
        w2n_store_col(col0, slot, expert, s0_lo, s0_hi, r0_lo, r0_hi, s2, out);
        w2n_store_col(col1, slot, expert, s1_lo, s1_hi, r0_lo, r0_hi, s2, out);
    }

    // 2. Single trailing block (blk_beg + 2 for np=0,1)
    if (has_3rd) {
        const int col0 = (blk_beg + 2) << 8;
        float256 s0_lo = {0}, s0_hi = {0};
#pragma clang loop unroll(disable)
        for (int sub = 0; sub < 4; ++sub) {
            const uchar256 a0 = w2n_dg64(raw_lo, sub);
            const int kb = sub << 6;
#pragma unroll 8
            for (int off = 0; off < 64; ++off) {
                const uchar256 bw0 = v_u8_ld_tnsr_b((int5){col0, kb + off, expert, 0, 0}, w2, SW_L0CS);
                const uchar256 b0 = v_u8_shuffle_b(a0, (uchar256)(0x80 | off), 0, a0);
                s0_lo = v_f8_mac_acc32_b(*((const minifloat256*)&b0), *((const minifloat256*)&bw0), s0_lo, SW_FP8_BIAS7);
            }
        }
#pragma clang loop unroll(disable)
        for (int sub = 0; sub < 4; ++sub) {
            const uchar256 a0 = w2n_dg64(raw_hi, sub);
            const int kb = 256 + (sub << 6);
#pragma unroll 8
            for (int off = 0; off < 64; ++off) {
                const uchar256 bw0 = v_u8_ld_tnsr_b((int5){col0, kb + off, expert, 0, 0}, w2, SW_L0CS);
                const uchar256 b0 = v_u8_shuffle_b(a0, (uchar256)(0x80 | off), 0, a0);
                s0_hi = v_f8_mac_acc32_b(*((const minifloat256*)&b0), *((const minifloat256*)&bw0), s0_hi, SW_FP8_BIAS7);
            }
        }
        w2n_store_col(col0, slot, expert, s0_lo, s0_hi, r0_lo, r0_hi, s2, out);
    }
}
