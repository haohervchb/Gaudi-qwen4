// SPDX-License-Identifier: Apache-2.0
// Qwen4-35B-A3B-FP8 Ultra-Fast 24-TPC FP8 MoE GEMV (Stage 2 `w2 [2048, 512, 256]` AND Unfused Stage 1 `w13 [1024, 2048, 256]`)!
//
// Features:
//   - Unified N-contiguous `[N, K, E]` layout (100% shared with MME `trans_b=false`)
//   - 256B bulk activation load (4 dual-groups/load -> 2x fewer activation loads!)
//   - Native `v_f8_mac_acc32_b(..., SW_FP8_BIAS7)` with 4-accumulator single / 2x2-accumulator pair
//   - Supports pair_mode (0=single 256-col, 1=pair 512-col, 2=auto) and identity_rows=1 for Stage 2 `w2`
//   - Writes F32 [N, S] directly into SRAM (zero BF16 pack/unpack overhead between w2 and combine!)
//   - LUT-free (`uses_hw_lut=0`), compact < 24 KiB `.text` for zero I-cache misses!
//
// Tensors (TPC dims, fastest first):
//   0  x_f8      F8   [K, R]        (w13: [2048, T]; w2: [512, S])
//   1  chunks    I32  [S + 1]
//   2  src_rows  I32  [S]           (ignored when identity_rows != 0)
//   3  w         F8   [N, K, E]
//   4  wscale    F32  [N, E]        (linear per-channel scales)
//   5  xscale    F32  [1, R]
//   6  out       F32  [N, S]        (SRAM output)
// SRFs:
//   0  int n_tpcs         (0 => 24)
//   1  int pair_mode      (0 = single 256-col, 1 = pair 512-col, 2 = auto)
//   2  int identity_rows  (0 = indirect via src_rows, 1 = source = begin for Stage 2 w2)
#pragma clang fp contract(off)

#include "direct_math.h"

#define Q4G_ACCUM_QUARTER(OUT, VALUE, Q) do { \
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

static inline float256 q4g_accum_linear(float256 value) {
    const int64 component = ((int64)read_lane_id_4b_b()) & 3;
    const uchar256 position = ((uchar256)read_lane_id_1b_b()) >> 4;
    const uchar256 mask_ = (position & 7) | ((position & 8) << 2) | 0x80;
    const bool64 p0_ = v_i32_cmp_eq_b(component, 0);
    const bool64 p1_ = v_i32_cmp_eq_b(component, 1);
    const bool64 p2_ = v_i32_cmp_eq_b(component, 2);
    const bool64 p3_ = v_i32_cmp_eq_b(component, 3);
    float256 result;
    Q4G_ACCUM_QUARTER(result.v1, value, 0);
    Q4G_ACCUM_QUARTER(result.v2, value, 1);
    Q4G_ACCUM_QUARTER(result.v3, value, 2);
    Q4G_ACCUM_QUARTER(result.v4, value, 3);
    return result;
}
#undef Q4G_ACCUM_QUARTER

#define Q4G_LOAD_ACT256(R) \
    const uchar256 raw##R = v_u8_ld_tnsr_b((int5){big * 256, source[R], 0, 0, 0}, x_f8); \
    uchar256 act##R##_arr[4]; \
    act##R##_arr[0] = v_u8_mov_dual_group_all_b(raw##R, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), raw##R); \
    act##R##_arr[1] = v_u8_mov_dual_group_all_b(raw##R, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), raw##R); \
    act##R##_arr[2] = v_u8_mov_dual_group_all_b(raw##R, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), raw##R); \
    act##R##_arr[3] = v_u8_mov_dual_group_all_b(raw##R, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), raw##R)

#define Q4G_PICK_ACT(R) const uchar256 act##R = act##R##_arr[sub]

#define Q4G_MAC1() do { \
    const uchar256 b0 = v_u8_shuffle_b(act0, (uchar256)(0x80 | offset), 0, act0); \
    sums[offset & 3] = v_f8_mac_acc32_b(*((const minifloat256*)&b0), weight, sums[offset & 3], SW_FP8_BIAS7); \
} while (0)

#define Q4G_MAC2(R) do { \
    const uchar256 b##R = v_u8_shuffle_b(act##R, (uchar256)(0x80 | offset), 0, act##R); \
    sums[R + 2 * (offset & 1)] = v_f8_mac_acc32_b(*((const minifloat256*)&b##R), weight, \
                                                  sums[R + 2 * (offset & 1)], SW_FP8_BIAS7); \
} while (0)

#define Q4G_FOLD(TO, FROM) do { \
    sums[TO].v1 += sums[FROM].v1; sums[TO].v2 += sums[FROM].v2; \
    sums[TO].v3 += sums[FROM].v3; sums[TO].v4 += sums[FROM].v4; \
} while (0)

#define Q4G_SINGLE_TILE(LOADS, PICKS, MACS) do { \
    for (int big = 0; big < (depth >> 8); ++big) { \
        LOADS \
        _Pragma("clang loop unroll(disable)") \
        for (int sub = 0; sub < 4; ++sub) { \
            PICKS \
            const int k_base = (big << 8) + (sub << 6); \
            _Pragma("unroll 8") \
            for (int offset = 0; offset < 64; ++offset) { \
                const uchar256 bytes = v_u8_ld_tnsr_b((int5){block << 8, k_base + offset, expert, 0, 0}, w); \
                const minifloat256 weight = *((const minifloat256*)&bytes); \
                MACS \
            } \
        } \
    } \
} while (0)

#define Q4G_PAIR_TILE(LOADS, PICKS, MACS) do { \
    for (int big = 0; big < (depth >> 8); ++big) { \
        LOADS \
        _Pragma("clang loop unroll(disable)") \
        for (int sub = 0; sub < 4; ++sub) { \
            PICKS \
            const int k_base = (big << 8) + (sub << 6); \
            _Pragma("unroll 8") \
            for (int offset = 0; offset < 64; ++offset) { \
                const uchar256 bytes0 = v_u8_ld_tnsr_b((int5){block << 8,         k_base + offset, expert, 0, 0}, w); \
                const uchar256 bytes1 = v_u8_ld_tnsr_b((int5){(block << 8) + 256, k_base + offset, expert, 0, 0}, w); \
                const minifloat256 w0 = *((const minifloat256*)&bytes0); \
                const minifloat256 w1 = *((const minifloat256*)&bytes1); \
                MACS \
            } \
        } \
    } \
} while (0)

#define Q4G_PMAC1_4ACC() do { \
    const uchar256 b0 = v_u8_shuffle_b(act0, (uchar256)(0x80 | offset), 0, act0); \
    const int p = offset & 1; \
    lo[p] = v_f8_mac_acc32_b(*((const minifloat256*)&b0), w0, lo[p], SW_FP8_BIAS7); \
    hi[p] = v_f8_mac_acc32_b(*((const minifloat256*)&b0), w1, hi[p], SW_FP8_BIAS7); \
} while (0)

#define Q4G_PMAC2(R) do { \
    const uchar256 b##R = v_u8_shuffle_b(act##R, (uchar256)(0x80 | offset), 0, act##R); \
    lo[R] = v_f8_mac_acc32_b(*((const minifloat256*)&b##R), w0, lo[R], SW_FP8_BIAS7); \
    hi[R] = v_f8_mac_acc32_b(*((const minifloat256*)&b##R), w1, hi[R], SW_FP8_BIAS7); \
} while (0)

static inline void q4g_store_256(tensor wscale, tensor out, float256 sum, int expert, int block, int slot, float r) {
    const float256 linear = q4g_accum_linear(sum);
    const int c = block << 8;
    const float64 y1 = (linear.v1 * r) * v_f32_ld_tnsr_b((int5){c,       expert, 0, 0, 0}, wscale);
    const float64 y2 = (linear.v2 * r) * v_f32_ld_tnsr_b((int5){c + 64,  expert, 0, 0, 0}, wscale);
    const float64 y3 = (linear.v3 * r) * v_f32_ld_tnsr_b((int5){c + 128, expert, 0, 0, 0}, wscale);
    const float64 y4 = (linear.v4 * r) * v_f32_ld_tnsr_b((int5){c + 192, expert, 0, 0, 0}, wscale);
    v_f32_st_tnsr((int5){c,       slot, 0, 0, 0}, out, y1);
    v_f32_st_tnsr((int5){c + 64,  slot, 0, 0, 0}, out, y2);
    v_f32_st_tnsr((int5){c + 128, slot, 0, 0, 0}, out, y3);
    v_f32_st_tnsr((int5){c + 192, slot, 0, 0, 0}, out, y4);
}

static void q4g_chunk_single(tensor x_f8, tensor src_rows, tensor w, tensor wscale, tensor xscale, tensor out,
                             int expert, int block, int begin, int count, int depth, int identity_rows) {
    int source[2];
    if (identity_rows) {
        source[0] = begin;
        source[1] = begin + (count > 1 ? 1 : 0);
    } else {
        source[0] = s_i32_ld_g((__global__ int*)gen_addr((int5){begin, 0, 0, 0, 0}, src_rows));
        source[1] = (count > 1)
            ? s_i32_ld_g((__global__ int*)gen_addr((int5){begin + 1, 0, 0, 0, 0}, src_rows))
            : source[0];
    }
    float256 sums[4] = {(float256){0}, (float256){0}, (float256){0}, (float256){0}};
    if (count == 1) {
        Q4G_SINGLE_TILE(Q4G_LOAD_ACT256(0);, Q4G_PICK_ACT(0);, Q4G_MAC1(););
        Q4G_FOLD(0, 1);
        Q4G_FOLD(2, 3);
        Q4G_FOLD(0, 2);
    } else {
        Q4G_SINGLE_TILE(Q4G_LOAD_ACT256(0); Q4G_LOAD_ACT256(1);,
                        Q4G_PICK_ACT(0); Q4G_PICK_ACT(1);,
                        Q4G_MAC2(0); Q4G_MAC2(1););
        Q4G_FOLD(0, 2);
        Q4G_FOLD(1, 3);
    }
    const float r0 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, source[0], 0, 0, 0}, xscale));
    q4g_store_256(wscale, out, sums[0], expert, block, begin, r0);
    if (count == 2) {
        const float r1 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, source[1], 0, 0, 0}, xscale));
        q4g_store_256(wscale, out, sums[1], expert, block, begin + 1, r1);
    }
}

static void q4g_chunk_pair(tensor x_f8, tensor src_rows, tensor w, tensor wscale, tensor xscale, tensor out,
                           int expert, int block, int begin, int count, int depth, int identity_rows) {
    int source[2];
    if (identity_rows) {
        source[0] = begin;
        source[1] = begin + (count > 1 ? 1 : 0);
    } else {
        source[0] = s_i32_ld_g((__global__ int*)gen_addr((int5){begin, 0, 0, 0, 0}, src_rows));
        source[1] = (count > 1)
            ? s_i32_ld_g((__global__ int*)gen_addr((int5){begin + 1, 0, 0, 0, 0}, src_rows))
            : source[0];
    }
    float256 lo[2] = {(float256){0}, (float256){0}};
    float256 hi[2] = {(float256){0}, (float256){0}};
    if (count == 1) {
        Q4G_PAIR_TILE(Q4G_LOAD_ACT256(0);, Q4G_PICK_ACT(0);, Q4G_PMAC1_4ACC(););
        lo[0].v1 += lo[1].v1; lo[0].v2 += lo[1].v2; lo[0].v3 += lo[1].v3; lo[0].v4 += lo[1].v4;
        hi[0].v1 += hi[1].v1; hi[0].v2 += hi[1].v2; hi[0].v3 += hi[1].v3; hi[0].v4 += hi[1].v4;
    } else {
        Q4G_PAIR_TILE(Q4G_LOAD_ACT256(0); Q4G_LOAD_ACT256(1);,
                      Q4G_PICK_ACT(0); Q4G_PICK_ACT(1);,
                      Q4G_PMAC2(0); Q4G_PMAC2(1););
    }
    const float r0 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, source[0], 0, 0, 0}, xscale));
    q4g_store_256(wscale, out, lo[0], expert, block,     begin, r0);
    q4g_store_256(wscale, out, hi[0], expert, block + 1, begin, r0);
    if (count == 2) {
        const float r1 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, source[1], 0, 0, 0}, xscale));
        q4g_store_256(wscale, out, lo[1], expert, block,     begin + 1, r1);
        q4g_store_256(wscale, out, hi[1], expert, block + 1, begin + 1, r1);
    }
}

void main(tensor x_f8, tensor chunks, tensor src_rows, tensor w, tensor wscale,
          tensor xscale, tensor out, int n_tpcs_srf, int pair_mode, int identity_rows) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int depth = get_dim_size(w, 1);         // 2048 (w13) or 512 (w2)
    const int blocks = get_dim_size(w, 0) >> 8;   // 4 (w13) or 8 (w2)
    const int n_chunks = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, chunks));
    if (n_chunks <= 0) return;

    int use_pair = (pair_mode == 1) && (blocks >= 2) && ((blocks & 1) == 0);
    if (pair_mode == 2 && blocks >= 2 && ((blocks & 1) == 0)) {
        const int s_rounds = (n_chunks * blocks + n_tpcs - 1) / n_tpcs;
        const int p_rounds = (n_chunks * (blocks >> 1) + n_tpcs - 1) / n_tpcs;
        if (5 * p_rounds <= 3 * s_rounds) use_pair = 1;
    }

    if (use_pair) {
        const int num_pairs = blocks >> 1;
        const int total_pairs = n_chunks * num_pairs;
#pragma nounroll
        for (int u = tid; u < total_pairs; u += n_tpcs) {
            const int c = u / num_pairs;
            const int p = u - c * num_pairs;
            const int desc = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + c, 0, 0, 0, 0}, chunks));
            q4g_chunk_pair(x_f8, src_rows, w, wscale, xscale, out,
                           desc & 0xff, p << 1, (desc >> 8) & 0xffff, desc >> 24, depth, identity_rows);
        }
    } else {
        const int total_s = n_chunks * blocks;
#pragma nounroll
        for (int u = tid; u < total_s; u += n_tpcs) {
            const int c = u / blocks;
            const int b = u - c * blocks;
            const int desc = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + c, 0, 0, 0, 0}, chunks));
            q4g_chunk_single(x_f8, src_rows, w, wscale, xscale, out,
                             desc & 0xff, b, (desc >> 8) & 0xffff, desc >> 24, depth, identity_rows);
        }
    }
}
