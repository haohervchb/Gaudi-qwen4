// SPDX-License-Identifier: Apache-2.0
// Phase 6C Custom Fused Kernel: Stage 2 24-TPC FP8 GEMV `w2 [2048, 512, E]` with Block-256 Activation Scales!
//
// Consumes `h_f8 [512, S]` + race-free `h_s [64, 2*S]` produced by `opt_dec_moe_gemv_w13_half.c`:
//   - big=0 (k=0..255) uses scale `h_s[0, 2*slot + 0]`
//   - big=1 (k=256..511) uses scale `h_s[0, 2*slot + 1]`
//   - Exact `sum = big0 * s_lo + big1 * s_hi` via 2 KiB VLM staging (zero div/NaN risk, higher accuracy!).
//
// Tensors (TPC dims, fastest first):
//   0  h_f8     F8   [512, S]
//   1  chunks   I32  [S + 1]
//   2  w2       F8   [2048, 512, E]
//   3  s2       F32  [2048, E]
//   4  h_s      F32  [64, 2 * S]
//   5  out      F32  [2048, S]      (SRAM output)
// SRFs:
//   0  int n_tpcs    (0 => 24)
//   1  int pair_mode (0 = single 256-col, 1 = pair 512-col, 2 = auto)
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 ow2_lo_vlm[16];  // 4 KiB VLM: up to 2 slots x 2 blocks x 4 float64

#define OW2_ACCUM_Q(OUT, VALUE, Q) do { \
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

static inline float256 ow2_accum_linear(float256 value) {
    const int64 component = ((int64)read_lane_id_4b_b()) & 3;
    const uchar256 position = ((uchar256)read_lane_id_1b_b()) >> 4;
    const uchar256 mask_ = (position & 7) | ((position & 8) << 2) | 0x80;
    const bool64 p0_ = v_i32_cmp_eq_b(component, 0);
    const bool64 p1_ = v_i32_cmp_eq_b(component, 1);
    const bool64 p2_ = v_i32_cmp_eq_b(component, 2);
    const bool64 p3_ = v_i32_cmp_eq_b(component, 3);
    float256 result;
    OW2_ACCUM_Q(result.v1, value, 0);
    OW2_ACCUM_Q(result.v2, value, 1);
    OW2_ACCUM_Q(result.v3, value, 2);
    OW2_ACCUM_Q(result.v4, value, 3);
    return result;
}
#undef OW2_ACCUM_Q

#define OW2_LOAD_ACT256(R) \
    const uchar256 raw##R = v_u8_ld_tnsr_b((int5){big * 256, begin + (R), 0, 0, 0}, h_f8); \
    uchar256 act##R##_arr[4]; \
    act##R##_arr[0] = v_u8_mov_dual_group_all_b(raw##R, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), raw##R); \
    act##R##_arr[1] = v_u8_mov_dual_group_all_b(raw##R, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), raw##R); \
    act##R##_arr[2] = v_u8_mov_dual_group_all_b(raw##R, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), raw##R); \
    act##R##_arr[3] = v_u8_mov_dual_group_all_b(raw##R, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), raw##R)

#define OW2_PICK(R) const uchar256 act##R = act##R##_arr[sub]

#define OW2_SINGLE_BIG(LOADS, PICKS, MACS) do { \
    LOADS \
    _Pragma("clang loop unroll(disable)") \
    for (int sub = 0; sub < 4; ++sub) { \
        PICKS \
        const int k_base = (big << 8) + (sub << 6); \
        _Pragma("unroll 8") \
        for (int offset = 0; offset < 64; ++offset) { \
            const uchar256 bytes = v_u8_ld_tnsr_b((int5){block << 8, k_base + offset, expert, 0, 0}, w2); \
            const minifloat256 weight = *((const minifloat256*)&bytes); \
            MACS \
        } \
    } \
} while (0)

#define OW2_PAIR_BIG(LOADS, PICKS, MACS) do { \
    LOADS \
    _Pragma("clang loop unroll(disable)") \
    for (int sub = 0; sub < 4; ++sub) { \
        PICKS \
        const int k_base = (big << 8) + (sub << 6); \
        _Pragma("unroll 8") \
        for (int offset = 0; offset < 64; ++offset) { \
            const uchar256 bytes0 = v_u8_ld_tnsr_b((int5){block << 8,         k_base + offset, expert, 0, 0}, w2); \
            const uchar256 bytes1 = v_u8_ld_tnsr_b((int5){(block << 8) + 256, k_base + offset, expert, 0, 0}, w2); \
            const minifloat256 w0 = *((const minifloat256*)&bytes0); \
            const minifloat256 w1 = *((const minifloat256*)&bytes1); \
            MACS \
        } \
    } \
} while (0)

#define OW2_MAC1() do { \
    const uchar256 b0 = v_u8_shuffle_b(act0, (uchar256)(0x80 | offset), 0, act0); \
    sums[0] = v_f8_mac_acc32_b(*((const minifloat256*)&b0), weight, sums[0], SW_FP8_BIAS7); \
} while (0)

#define OW2_MAC2(R) do { \
    const uchar256 b##R = v_u8_shuffle_b(act##R, (uchar256)(0x80 | offset), 0, act##R); \
    sums[R] = v_f8_mac_acc32_b(*((const minifloat256*)&b##R), weight, sums[R], SW_FP8_BIAS7); \
} while (0)

#define OW2_PMAC1() do { \
    const uchar256 b0 = v_u8_shuffle_b(act0, (uchar256)(0x80 | offset), 0, act0); \
    lo[0] = v_f8_mac_acc32_b(*((const minifloat256*)&b0), w0, lo[0], SW_FP8_BIAS7); \
    hi[0] = v_f8_mac_acc32_b(*((const minifloat256*)&b0), w1, hi[0], SW_FP8_BIAS7); \
} while (0)

#define OW2_PMAC2(R) do { \
    const uchar256 b##R = v_u8_shuffle_b(act##R, (uchar256)(0x80 | offset), 0, act##R); \
    lo[R] = v_f8_mac_acc32_b(*((const minifloat256*)&b##R), w0, lo[R], SW_FP8_BIAS7); \
    hi[R] = v_f8_mac_acc32_b(*((const minifloat256*)&b##R), w1, hi[R], SW_FP8_BIAS7); \
} while (0)

#define OW2_FOLD(TO, FROM) do { \
    sums[TO].v1 += sums[FROM].v1; sums[TO].v2 += sums[FROM].v2; \
    sums[TO].v3 += sums[FROM].v3; sums[TO].v4 += sums[FROM].v4; \
} while (0)

static inline void ow2_save_scaled(int voff, float256 s, float64 sc) {
    ow2_lo_vlm[voff + 0] = s.v1 * sc;
    ow2_lo_vlm[voff + 1] = s.v2 * sc;
    ow2_lo_vlm[voff + 2] = s.v3 * sc;
    ow2_lo_vlm[voff + 3] = s.v4 * sc;
}

static inline void ow2_combine_store(tensor s2, tensor out, int voff, float256 s_hi, float64 sc_hi,
                                     int expert, int block, int slot) {
    float256 tot;
    tot.v1 = v_f32_mac_b(s_hi.v1, sc_hi, ow2_lo_vlm[voff + 0]);
    tot.v2 = v_f32_mac_b(s_hi.v2, sc_hi, ow2_lo_vlm[voff + 1]);
    tot.v3 = v_f32_mac_b(s_hi.v3, sc_hi, ow2_lo_vlm[voff + 2]);
    tot.v4 = v_f32_mac_b(s_hi.v4, sc_hi, ow2_lo_vlm[voff + 3]);
    const float256 lin = ow2_accum_linear(tot);
    const int c = block << 8;
    v_f32_st_tnsr((int5){c,       slot, 0, 0, 0}, out, lin.v1 * v_f32_ld_tnsr_b((int5){c,       expert, 0, 0, 0}, s2));
    v_f32_st_tnsr((int5){c + 64,  slot, 0, 0, 0}, out, lin.v2 * v_f32_ld_tnsr_b((int5){c + 64,  expert, 0, 0, 0}, s2));
    v_f32_st_tnsr((int5){c + 128, slot, 0, 0, 0}, out, lin.v3 * v_f32_ld_tnsr_b((int5){c + 128, expert, 0, 0, 0}, s2));
    v_f32_st_tnsr((int5){c + 192, slot, 0, 0, 0}, out, lin.v4 * v_f32_ld_tnsr_b((int5){c + 192, expert, 0, 0, 0}, s2));
}

static void ow2_chunk_single(tensor h_f8, tensor w2, tensor s2, tensor h_s, tensor out,
                             int expert, int block, int begin, int count) {
    // 1-cycle SRAM vector loads (bypass scalar L1D completely -> eliminates 4 x 215ns cold L1D misses!)
    const float64 r0_lo = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, (begin << 1) | 0, 0, 0, 0}, h_s), 0);
    const float64 r0_hi = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, (begin << 1) | 1, 0, 0, 0}, h_s), 0);
    const float64 r1_lo = (count > 1) ? v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, ((begin + 1) << 1) | 0, 0, 0, 0}, h_s), 0) : (float64)0.0f;
    const float64 r1_hi = (count > 1) ? v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, ((begin + 1) << 1) | 1, 0, 0, 0}, h_s), 0) : (float64)0.0f;

    #pragma clang loop unroll(disable)
    for (int big = 0; big < 2; ++big) {
        float256 sums[2] = {(float256){0}, (float256){0}};
        if (count == 1) {
            OW2_SINGLE_BIG(OW2_LOAD_ACT256(0);, OW2_PICK(0);, OW2_MAC1(););
            if (big == 0) ow2_save_scaled(0, sums[0], r0_lo);
            else ow2_combine_store(s2, out, 0, sums[0], r0_hi, expert, block, begin);
        } else {
            OW2_SINGLE_BIG(OW2_LOAD_ACT256(0); OW2_LOAD_ACT256(1);,
                           OW2_PICK(0); OW2_PICK(1);,
                           OW2_MAC2(0); OW2_MAC2(1););
            if (big == 0) {
                ow2_save_scaled(0, sums[0], r0_lo);
                ow2_save_scaled(4, sums[1], r1_lo);
            } else {
                ow2_combine_store(s2, out, 0, sums[0], r0_hi, expert, block, begin);
                ow2_combine_store(s2, out, 4, sums[1], r1_hi, expert, block, begin + 1);
            }
        }
    }
}

static void ow2_chunk_pair(tensor h_f8, tensor w2, tensor s2, tensor h_s, tensor out,
                           int expert, int block, int begin, int count) {
    const float64 r0_lo = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, (begin << 1) | 0, 0, 0, 0}, h_s), 0);
    const float64 r0_hi = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, (begin << 1) | 1, 0, 0, 0}, h_s), 0);
    const float64 r1_lo = (count > 1) ? v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, ((begin + 1) << 1) | 0, 0, 0, 0}, h_s), 0) : (float64)0.0f;
    const float64 r1_hi = (count > 1) ? v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, ((begin + 1) << 1) | 1, 0, 0, 0}, h_s), 0) : (float64)0.0f;

    #pragma clang loop unroll(disable)
    for (int big = 0; big < 2; ++big) {
        float256 lo[2] = {(float256){0}, (float256){0}};
        float256 hi[2] = {(float256){0}, (float256){0}};
        if (count == 1) {
            OW2_PAIR_BIG(OW2_LOAD_ACT256(0);, OW2_PICK(0);, OW2_PMAC1(););
            if (big == 0) {
                ow2_save_scaled(0, lo[0], r0_lo);
                ow2_save_scaled(4, hi[0], r0_lo);
            } else {
                ow2_combine_store(s2, out, 0, lo[0], r0_hi, expert, block,     begin);
                ow2_combine_store(s2, out, 4, hi[0], r0_hi, expert, block + 1, begin);
            }
        } else {
            OW2_PAIR_BIG(OW2_LOAD_ACT256(0); OW2_LOAD_ACT256(1);,
                         OW2_PICK(0); OW2_PICK(1);,
                         OW2_PMAC2(0); OW2_PMAC2(1););
            if (big == 0) {
                ow2_save_scaled(0,  lo[0], r0_lo);
                ow2_save_scaled(4,  hi[0], r0_lo);
                ow2_save_scaled(8,  lo[1], r1_lo);
                ow2_save_scaled(12, hi[1], r1_lo);
            } else {
                ow2_combine_store(s2, out, 0,  lo[0], r0_hi, expert, block,     begin);
                ow2_combine_store(s2, out, 4,  hi[0], r0_hi, expert, block + 1, begin);
                ow2_combine_store(s2, out, 8,  lo[1], r1_hi, expert, block,     begin + 1);
                ow2_combine_store(s2, out, 12, hi[1], r1_hi, expert, block + 1, begin + 1);
            }
        }
    }
}

void main(tensor h_f8, tensor chunks, tensor w2, tensor s2, tensor h_s, tensor out,
          int n_tpcs_srf, int pair_mode) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs = (n_tpcs_srf > 0) ? n_tpcs_srf : 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int blocks = 8;  // 2048 / 256
    const int n_chunks = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, chunks));
    if (n_chunks <= 0) return;

    int use_pair = (pair_mode == 1);
    if (pair_mode == 2) {
        const int s_rounds = (n_chunks * blocks + n_tpcs - 1) / n_tpcs;
        const int p_rounds = (n_chunks * 4 + n_tpcs - 1) / n_tpcs;
        if (5 * p_rounds <= 3 * s_rounds) use_pair = 1;
    }

    if (use_pair) {
        const int total_pairs = n_chunks << 2;
        const int n_rounds = (total_pairs + n_tpcs - 1) / n_tpcs;
#pragma nounroll
        for (int rnd = 0; rnd < n_rounds; ++rnd) {
            const int lane = (rnd & 1) ? (n_tpcs - 1 - tid) : tid;
            const int u = rnd * n_tpcs + lane;
            if (u >= total_pairs) continue;
            const int c = u >> 2;
            const int p = u & 3;
            const int desc = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + c, 0, 0, 0, 0}, chunks));
            ow2_chunk_pair(h_f8, w2, s2, h_s, out, desc & 0xff, p << 1, (desc >> 8) & 0xffff, desc >> 24);
        }
    } else {
        const int total_s = n_chunks << 3;
        const int n_rounds = (total_s + n_tpcs - 1) / n_tpcs;
#pragma nounroll
        for (int rnd = 0; rnd < n_rounds; ++rnd) {
            const int lane = (rnd & 1) ? (n_tpcs - 1 - tid) : tid;
            const int u = rnd * n_tpcs + lane;
            if (u >= total_s) continue;
            const int c = u >> 3;
            const int b = u & 7;
            const int desc = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + c, 0, 0, 0, 0}, chunks));
            ow2_chunk_single(h_f8, w2, s2, h_s, out, desc & 0xff, b, (desc >> 8) & 0xffff, desc >> 24);
        }
    }
}
