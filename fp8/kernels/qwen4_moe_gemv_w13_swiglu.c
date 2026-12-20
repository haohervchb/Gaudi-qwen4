// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Stage 1 Mega-Fused 24-TPC FP8 GEMV `w13 + SwiGLU + Gaudi2-Safe FP8 Quant`!
//
// Operates directly on unified N-contiguous `w13 [1024, 2048, 256]` (TPC dim 0 fastest = N=1024 = [gate(512), up(512)]):
//   - Pass 0: col0 = 0   (gate[0..255])   + col1 = 512 (up[0..255])   -> SiLU(g)*u -> VLM sw_buf[s][0..3]
//   - Pass 1: col0 = 256 (gate[256..511]) + col1 = 768 (up[256..511]) -> SiLU(g)*u -> VLM sw_buf[s][4..7]
//   - Exact FP32 amax across all 512 elements -> Gaudi2-safe FP8 scale (max=240.0) -> stores h_f8 [512, S] & h_s [1, S]!
//   - ZERO intermediate gu_raw write/read, ZERO HW LUT (`uses_hw_lut=0`), 4 KiB VLM, < 20 KiB .text!
//
// Tensors (TPC dims, fastest first):
//   0  x_f8      F8   [2048, T]
//   1  chunks    I32  [S + 1]        (chunks[0] = n_chunks; chunks[1+c] = (count << 24) | (begin << 8) | expert)
//   2  src_rows  I32  [S]            (slot -> tok_idx)
//   3  w13       F8   [1024, 2048, E]
//   4  s13       F32  [1024, E]      (linear per-channel scales)
//   5  x_s       F32  [1, T]
//   6  h_f8      F8   [512, S]       (SRAM output)
//   7  h_s       F32  [1, S]         (SRAM output)
// SRFs:
//   0  int n_tpcs  (0 => 24)
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 q4_sw_buf[2][8];  // 2 slots x 512 FP32 = 4 KiB VLM

// LUT-free unpack of Gaudi2 v_f8_mac_acc32_b 4-way interleaved float256 accumulator -> linear [0..63, 64..127, 128..191, 192..255].
#define Q4_ACCUM_QUARTER(OUT, VALUE, Q) do { \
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

static inline float256 q4_accum_linear(float256 value) {
    const int64 component = ((int64)read_lane_id_4b_b()) & 3;
    const uchar256 position = ((uchar256)read_lane_id_1b_b()) >> 4;
    const uchar256 mask_ = (position & 7) | ((position & 8) << 2) | 0x80;
    const bool64 p0_ = v_i32_cmp_eq_b(component, 0);
    const bool64 p1_ = v_i32_cmp_eq_b(component, 1);
    const bool64 p2_ = v_i32_cmp_eq_b(component, 2);
    const bool64 p3_ = v_i32_cmp_eq_b(component, 3);
    float256 result;
    Q4_ACCUM_QUARTER(result.v1, value, 0);
    Q4_ACCUM_QUARTER(result.v2, value, 1);
    Q4_ACCUM_QUARTER(result.v3, value, 2);
    Q4_ACCUM_QUARTER(result.v4, value, 3);
    return result;
}
#undef Q4_ACCUM_QUARTER

#define Q4_LOAD_ACT256(R) \
    const uchar256 raw##R = v_u8_ld_tnsr_b((int5){big * 256, source[R], 0, 0, 0}, x_f8); \
    uchar256 act##R##_arr[4]; \
    act##R##_arr[0] = v_u8_mov_dual_group_all_b(raw##R, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), raw##R); \
    act##R##_arr[1] = v_u8_mov_dual_group_all_b(raw##R, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), raw##R); \
    act##R##_arr[2] = v_u8_mov_dual_group_all_b(raw##R, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), raw##R); \
    act##R##_arr[3] = v_u8_mov_dual_group_all_b(raw##R, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), raw##R)

#define Q4_PICK_ACT(R) const uchar256 act##R = act##R##_arr[sub]

#define Q4_PMAC1_4ACC() do { \
    const uchar256 b0 = v_u8_shuffle_b(act0, (uchar256)(0x80 | offset), 0, act0); \
    const int p = offset & 1; \
    lo[p] = v_f8_mac_acc32_b(*((const minifloat256*)&b0), w0, lo[p], SW_FP8_BIAS7); \
    hi[p] = v_f8_mac_acc32_b(*((const minifloat256*)&b0), w1, hi[p], SW_FP8_BIAS7); \
} while (0)

#define Q4_PMAC2(R) do { \
    const uchar256 b##R = v_u8_shuffle_b(act##R, (uchar256)(0x80 | offset), 0, act##R); \
    lo[R] = v_f8_mac_acc32_b(*((const minifloat256*)&b##R), w0, lo[R], SW_FP8_BIAS7); \
    hi[R] = v_f8_mac_acc32_b(*((const minifloat256*)&b##R), w1, hi[R], SW_FP8_BIAS7); \
} while (0)

#define Q4_PTILE_COLS(LOADS, PICKS, MACS) do { \
    for (int big = 0; big < (depth >> 8); ++big) { \
        LOADS \
        _Pragma("clang loop unroll(disable)") \
        for (int sub = 0; sub < 4; ++sub) { \
            PICKS \
            const int k_base = (big << 8) + (sub << 6); \
            _Pragma("unroll 8") \
            for (int offset = 0; offset < 64; ++offset) { \
                const uchar256 bytes0 = v_u8_ld_tnsr_b((int5){col0, k_base + offset, expert, 0, 0}, w13); \
                const uchar256 bytes1 = v_u8_ld_tnsr_b((int5){col1, k_base + offset, expert, 0, 0}, w13); \
                const minifloat256 w0 = *((const minifloat256*)&bytes0); \
                const minifloat256 w1 = *((const minifloat256*)&bytes1); \
                MACS \
            } \
        } \
    } \
} while (0)

static inline void q4_emit_slot_fp8_512(tensor h_f8, tensor h_s, int slot, int sidx) {
    const float64 h0 = q4_sw_buf[sidx][0];
    const float64 h1 = q4_sw_buf[sidx][1];
    const float64 h2 = q4_sw_buf[sidx][2];
    const float64 h3 = q4_sw_buf[sidx][3];
    const float64 h4 = q4_sw_buf[sidx][4];
    const float64 h5 = q4_sw_buf[sidx][5];
    const float64 h6 = q4_sw_buf[sidx][6];
    const float64 h7 = q4_sw_buf[sidx][7];

    const float64 m0 = v_f32_max_b(v_f32_max_b(v_f32_abs_b(h0), v_f32_abs_b(h1)),
                                   v_f32_max_b(v_f32_abs_b(h2), v_f32_abs_b(h3)));
    const float64 m1 = v_f32_max_b(v_f32_max_b(v_f32_abs_b(h4), v_f32_abs_b(h5)),
                                   v_f32_max_b(v_f32_abs_b(h6), v_f32_abs_b(h7)));
    const float64 amax = dm_row_max(v_f32_max_b(m0, m1));
    const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-12f);
    const float64 inv_sc = sc_p.v2;
    v_f32_st_tnsr_partial((int5){0, slot, 0, 0, 0}, h_s, sc_p.v1, 0, 0);

    const float64 z0 = h0 * inv_sc, z1 = h1 * inv_sc, z2 = h2 * inv_sc, z3 = h3 * inv_sc;
    const float64 z4 = h4 * inv_sc, z5 = h5 * inv_sc, z6 = h6 * inv_sc, z7 = h7 * inv_sc;
    bfloat128 b0, b1, b2, b3;
    DM_F32_QUAD_TO_BF16_LINEAR(z0, z1, z2, z3, z4, z5, z6, z7, b0, b1, b2, b3);
    minifloat256 q0, q1;
    DM_BF16_QUAD_TO_F8_256(b0, b1, b2, b3, q0, q1);
    v_f8_st_tnsr((int5){0,   slot, 0, 0, 0}, h_f8, q0);
    v_f8_st_tnsr((int5){256, slot, 0, 0, 0}, h_f8, q1);
}

void main(tensor x_f8, tensor chunks, tensor src_rows, tensor w13, tensor s13,
          tensor x_s, tensor h_f8, tensor h_s, int n_tpcs_srf) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int depth = get_dim_size(w13, 1);  // 2048
    const int n_chunks = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, chunks));
    if (n_chunks <= 0) return;

#pragma nounroll
    for (int c = tid; c < n_chunks; c += n_tpcs) {
        const int desc = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + c, 0, 0, 0, 0}, chunks));
        const int expert = desc & 0xff;
        const int begin = (desc >> 8) & 0xffff;
        const int count = desc >> 24;

        int source[2];
        source[0] = s_i32_ld_g((__global__ int*)gen_addr((int5){begin, 0, 0, 0, 0}, src_rows));
        source[1] = (count > 1)
            ? s_i32_ld_g((__global__ int*)gen_addr((int5){begin + 1, 0, 0, 0, 0}, src_rows))
            : source[0];
        const float r0 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, source[0], 0, 0, 0}, x_s));
        const float r1 = (count > 1)
            ? s_f32_ld_g((__global__ float*)gen_addr((int5){0, source[1], 0, 0, 0}, x_s))
            : 0.0f;

        // 2 passes covering ALL 512 gate + 512 up cols (exact 2 x 256 cols, zero tail!)
#pragma nounroll
        for (int pass = 0; pass < 2; ++pass) {
            const int col0 = pass << 8;          // 0, 256
            const int col1 = 512 + (pass << 8);  // 512, 768
            float256 lo[2] = {(float256){0}, (float256){0}};
            float256 hi[2] = {(float256){0}, (float256){0}};
            if (count == 1) {
                Q4_PTILE_COLS(Q4_LOAD_ACT256(0);, Q4_PICK_ACT(0);, Q4_PMAC1_4ACC(););
                lo[0].v1 += lo[1].v1; lo[0].v2 += lo[1].v2; lo[0].v3 += lo[1].v3; lo[0].v4 += lo[1].v4;
                hi[0].v1 += hi[1].v1; hi[0].v2 += hi[1].v2; hi[0].v3 += hi[1].v3; hi[0].v4 += hi[1].v4;
            } else {
                Q4_PTILE_COLS(Q4_LOAD_ACT256(0); Q4_LOAD_ACT256(1);,
                              Q4_PICK_ACT(0); Q4_PICK_ACT(1);,
                              Q4_PMAC2(0); Q4_PMAC2(1););
            }

            const float64 wg1 = v_f32_ld_tnsr_b((int5){col0,       expert, 0, 0, 0}, s13);
            const float64 wg2 = v_f32_ld_tnsr_b((int5){col0 + 64,  expert, 0, 0, 0}, s13);
            const float64 wg3 = v_f32_ld_tnsr_b((int5){col0 + 128, expert, 0, 0, 0}, s13);
            const float64 wg4 = v_f32_ld_tnsr_b((int5){col0 + 192, expert, 0, 0, 0}, s13);
            const float64 wu1 = v_f32_ld_tnsr_b((int5){col1,       expert, 0, 0, 0}, s13);
            const float64 wu2 = v_f32_ld_tnsr_b((int5){col1 + 64,  expert, 0, 0, 0}, s13);
            const float64 wu3 = v_f32_ld_tnsr_b((int5){col1 + 128, expert, 0, 0, 0}, s13);
            const float64 wu4 = v_f32_ld_tnsr_b((int5){col1 + 192, expert, 0, 0, 0}, s13);
            const int vo = pass << 2;
            {
                const float256 gl = q4_accum_linear(lo[0]);
                const float256 ul = q4_accum_linear(hi[0]);
                const float64 g1 = (gl.v1 * r0) * wg1;
                const float64 g2 = (gl.v2 * r0) * wg2;
                const float64 g3 = (gl.v3 * r0) * wg3;
                const float64 g4 = (gl.v4 * r0) * wg4;
                float64 s0, s1, s2, s3;
                DM_SILU4_F32(g1, g2, g3, g4, s0, s1, s2, s3);
                q4_sw_buf[0][vo + 0] = s0 * ((ul.v1 * r0) * wu1);
                q4_sw_buf[0][vo + 1] = s1 * ((ul.v2 * r0) * wu2);
                q4_sw_buf[0][vo + 2] = s2 * ((ul.v3 * r0) * wu3);
                q4_sw_buf[0][vo + 3] = s3 * ((ul.v4 * r0) * wu4);
            }
            if (count == 2) {
                const float256 gl = q4_accum_linear(lo[1]);
                const float256 ul = q4_accum_linear(hi[1]);
                const float64 g1 = (gl.v1 * r1) * wg1;
                const float64 g2 = (gl.v2 * r1) * wg2;
                const float64 g3 = (gl.v3 * r1) * wg3;
                const float64 g4 = (gl.v4 * r1) * wg4;
                float64 s0, s1, s2, s3;
                DM_SILU4_F32(g1, g2, g3, g4, s0, s1, s2, s3);
                q4_sw_buf[1][vo + 0] = s0 * ((ul.v1 * r1) * wu1);
                q4_sw_buf[1][vo + 1] = s1 * ((ul.v2 * r1) * wu2);
                q4_sw_buf[1][vo + 2] = s2 * ((ul.v3 * r1) * wu3);
                q4_sw_buf[1][vo + 3] = s3 * ((ul.v4 * r1) * wu4);
            }
        }

        q4_emit_slot_fp8_512(h_f8, h_s, begin, 0);
        if (count == 2) q4_emit_slot_fp8_512(h_f8, h_s, begin + 1, 1);
    }
}
